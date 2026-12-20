import logging
import os
import time
import requests
from datetime import timedelta

# NOTE: python-dotenv is a heavy optional dependency used only by load_vars
# (credential loading for the soil-moisture path). It is imported lazily so
# lightweight consumers like combine_data work with only the core requirements.


# Additional function to display the beginning and ending of the dataframe
def preview_data(df, num_rows=4):
    logging.info("First few rows:")
    logging.info(df.head(num_rows))
    logging.info("\nLast few rows:")
    logging.info(df.tail(num_rows))


class DailyQuotaExhausted(Exception):
    """The service refuses further requests today; carrying on would only skip data."""


QUOTA_POLL_S = 900      # re-check at least this often while an hourly quota is used up
QUOTA_MAX_WAITS = 12


def request_with_retry(url, params=None, headers=None, timeout=60, retries=3, backoff=2,
                       wait_for_quota=False):
    """
    GET a URL with a timeout and simple exponential backoff.

    Returns the Response on HTTP 200, or None if every attempt failed. The flow
    fetchers depend on this because their upstream services (USGS IV, CO DWR)
    are slow and occasionally flaky on long-range requests. Handles HTTP 429
    `Retry-After` headers and Open-Meteo's minutely rate-limit window cleanly.

    With `wait_for_quota`, an hourly quota is waited out and a daily one raises
    DailyQuotaExhausted, so long syncs do not silently skip data.
    """
    attempt = quota_waits = 0
    while attempt < retries:
        sleep_s = backoff ** attempt
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
            if response.status_code == 200:
                return response
            logging.warning("HTTP %s from %s (attempt %d/%d)",
                            response.status_code, url, attempt + 1, retries)
            if response.status_code == 429:
                body = (response.text or '').lower()
                if wait_for_quota and 'daily' in body:
                    raise DailyQuotaExhausted(url)
                if wait_for_quota and 'hourly' in body and quota_waits < QUOTA_MAX_WAITS:
                    quota_waits += 1
                    wait_s = min(3600 - time.time() % 3600 + 15, QUOTA_POLL_S)
                    logging.warning("Hourly quota used up for %s; waiting %.0f min", url, wait_s / 60)
                    time.sleep(wait_s)
                    continue
                if 'daily' in body or 'hourly' in body:
                    logging.warning("Rate-limit quota exhausted for %s; not retrying", url)
                    return None
                ra = response.headers.get('Retry-After')
                if ra and ra.isdigit():
                    sleep_s = min(int(ra), 90)
                elif 'minutely' in body:
                    sleep_s = 65
        except requests.exceptions.RequestException as e:
            logging.warning("Request error for %s: %s (attempt %d/%d)",
                            url, e, attempt + 1, retries)
        if attempt < retries - 1:
            time.sleep(sleep_s)
        attempt += 1
    logging.error("Giving up on %s after %d attempts", url, retries)
    return None


def date_chunks(start_date, end_date, max_days=366):
    """
    Yield (chunk_start, chunk_end) datetime pairs covering [start_date, end_date]
    in windows of at most `max_days` days.

    Long-range requests to the USGS IV service are silently truncated, so the
    flow fetchers request one bounded chunk at a time and concatenate.
    """
    current = start_date
    while current <= end_date:
        chunk_end = min(current + timedelta(days=max_days - 1), end_date)
        yield current, chunk_end
        current = chunk_end + timedelta(days=1)


def load_vars():
    """
    Load credentials from creds.env into the environment.

    Returns True if all required variables are present, False otherwise. This
    function must never exit the process: importing a data module should not
    kill the interpreter just because credentials are absent (e.g. in CI or
    when running the test suite).
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        logging.warning("python-dotenv not installed; skipping creds.env load")
        load_dotenv = None

    script_dir = os.path.dirname(os.path.abspath(__file__))
    cred_env_path = os.path.join(script_dir, 'creds.env')
    if load_dotenv is not None and os.path.exists(cred_env_path):
        load_dotenv(cred_env_path)
        logging.info(f"Loaded environment variables from {cred_env_path}")
    elif load_dotenv is not None:
        logging.warning(f"creds.env file not found at {cred_env_path}")

    required = ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD",
                "EROS_API_KEY", "EROS_USERNAME", "EROS_PASSWORD"]
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        logging.warning(f"Missing required environment variables: {missing}")
        return False
    logging.info("environment variables are set")
    return True
