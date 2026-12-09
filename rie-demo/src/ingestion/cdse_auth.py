import os
import requests


AUTH_URL = (
    "https://identity.dataspace.copernicus.eu/"
    "auth/realms/CDSE/protocol/openid-connect/token"
)

CLIENT_ID = "cdse-public"


def get_access_token():
    username = os.environ.get("CDSE_USERNAME")
    password = os.environ.get("CDSE_PASSWORD")

    if not username or not password:
        raise RuntimeError(
            "CDSE_USERNAME or CDSE_PASSWORD is not set."
        )

    response = requests.post(
        AUTH_URL,
        data={
            "client_id": CLIENT_ID,
            "grant_type": "password",
            "username": username,
            "password": password,
        },
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
        },
        timeout=30,
    )

    if response.status_code != 200:
        print("=" * 60)
        print("CDSE AUTHENTICATION FAILED")
        print("=" * 60)
        print(f"HTTP STATUS : {response.status_code}")

        try:
            error = response.json()
            print(f"ERROR      : {error.get('error')}")
            print(f"DESCRIPTION: {error.get('error_description')}")
        except ValueError:
            print(f"RESPONSE   : {response.text}")

        print("=" * 60)

        raise SystemExit(1)

    data = response.json()

    token = data.get("access_token")

    if not token:
        raise RuntimeError(
            "Authentication response did not contain an access token."
        )

    return token


if __name__ == "__main__":
    token = get_access_token()

    print("=" * 60)
    print("RIE — CDSE AUTHENTICATION")
    print("=" * 60)
    print("STATUS : AUTHENTICATED")
    print("TOKEN  : RECEIVED")
    print("=" * 60)