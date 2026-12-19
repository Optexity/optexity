from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from optexity.utils.proxy_config import (
    PROXY_ASSIGNMENT,
    ProxyAssignment,
    fetch_proxy_settings,
    pick_proxy,
    pick_random_proxy,
)

A, B, C = (
    "http://isp.example:8001",
    "http://isp.example:8002",
    "http://isp.example:8003",
)
POOL = SimpleNamespace(
    PROXY_URL=f"{A},{B},{C}",
    PROXY_USERNAME="user-a",
    PROXY_PASSWORD="secret",
    PROXY_PROVIDER="other",
    PROXY_COUNTRY=None,
)


class TestPickProxy:
    def test_returns_the_requested_entry(self):
        assert {pick_proxy(POOL, B).url for _ in range(20)} == {B}

    def test_uses_the_running_tasks_assignment_and_marks_it_used(self):
        assignment = ProxyAssignment(C)
        token = PROXY_ASSIGNMENT.set(assignment)
        try:
            assert pick_proxy(POOL).url == C
        finally:
            PROXY_ASSIGNMENT.reset(token)
        assert assignment.used

    def test_falls_back_to_any_entry_for_an_unknown_url(self):
        assert pick_proxy(POOL, "http://gone.example:9999").url in {A, B, C}

    def test_none_without_a_pool(self):
        assert pick_proxy(SimpleNamespace(PROXY_URL=None), A) is None


class TestPickRandomProxy:
    def test_stays_random_even_with_an_assignment(self):
        token = PROXY_ASSIGNMENT.set(ProxyAssignment(A))
        try:
            assert {pick_random_proxy(POOL).url for _ in range(200)} == {A, B, C}
        finally:
            PROXY_ASSIGNMENT.reset(token)


class TestFetchProxySettings:
    def test_fetches_and_decrypts_live_config_with_service_key(self):
        import json

        from cryptography.fernet import Fernet

        key = Fernet.generate_key().decode("ascii")
        token = (
            Fernet(key.encode())
            .encrypt(
                json.dumps(
                    {
                        "proxy_url": B,
                        "proxy_username": None,
                        "proxy_password": None,
                        "proxy_country": "US",
                        "proxy_provider": "other",
                    }
                ).encode("utf-8")
            )
            .decode("ascii")
        )
        local = SimpleNamespace(
            SERVER_URL="http://opcloud.internal:9000",
            SERVICE_KEY="svc-token",
            FERNET_SECRET_KEY=key,
            PROXY_URL=A,
        )
        fake_resp = MagicMock()
        fake_resp.json.return_value = {"success": True, "encrypted_data": token}
        with patch(
            "optexity.utils.proxy_config.httpx.get", return_value=fake_resp
        ) as m:
            fetched = fetch_proxy_settings(local)
        m.assert_called_once_with(
            "http://opcloud.internal:9000/api/v1/get_proxy_config",
            headers={"x-service-key": "svc-token"},
            timeout=5.0,
        )
        assert fetched.PROXY_URL == B
        assert fetched.PROXY_COUNTRY == "US"
        assert fetched.PROXY_PROVIDER == "other"

    def test_falls_back_to_local_settings_on_error(self):
        from cryptography.fernet import Fernet

        local = SimpleNamespace(
            SERVER_URL="http://opcloud.internal:9000",
            SERVICE_KEY="svc-token",
            FERNET_SECRET_KEY=Fernet.generate_key().decode("ascii"),
            PROXY_URL=A,
        )
        with patch(
            "optexity.utils.proxy_config.httpx.get", side_effect=RuntimeError("boom")
        ):
            assert fetch_proxy_settings(local) is local

    def test_returns_local_settings_when_service_key_missing(self):
        local = SimpleNamespace(
            SERVER_URL="http://opcloud.internal:9000",
            SERVICE_KEY=None,
            FERNET_SECRET_KEY=None,
            PROXY_URL=A,
        )
        assert fetch_proxy_settings(local) is local
