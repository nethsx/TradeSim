"""Regression coverage for account isolation and stable dashboard navigation."""

from unittest.mock import PropertyMock

import pytest
from nicegui import Client, app, ui
from starlette.requests import Request

from gui import accounts, state


def test_portfolio_claim_and_account_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "SAVE_DIR", str(tmp_path))
    legacy_save = tmp_path / "portfolio_demo.json"
    legacy_save.write_text("existing portfolio", encoding="utf-8")
    code = accounts.create_claim("demo")

    assert accounts.register("TraderOne", "test-password-one", code) == ("TraderOne", "demo")
    assert accounts.authenticate("traderone", "test-password-one") == ("TraderOne", "demo")
    assert accounts.authenticate("TraderOne", "incorrect-password") is None
    with pytest.raises(ValueError, match="already been used"):
        accounts.register("TraderTwo", "test-password-two", code)
    assert accounts.register("TraderTwo", "test-password-two")[1] != "demo"
    assert legacy_save.read_text(encoding="utf-8") == "existing portfolio"


def test_login_gate_and_single_click_navigation(tmp_path, monkeypatch):
    from main_gui import index, sign_in, dashboard as show_dashboard
    from nicegui import json

    monkeypatch.setattr(state, "SAVE_DIR", str(tmp_path))
    storage = {}
    monkeypatch.setattr(type(app.storage), "user", PropertyMock(return_value=storage))
    request = Request({
        "type": "http",
        "path": "/",
        "headers": [],
        "session": {"id": "navigation-test"},
        "query_string": b"profile=default",
    })

    def click(client, button):
        listener = next(iter(button._event_listeners))
        client.handle_event({"id": button.id, "listener_id": listener, "args": []})

    with Client(ui.page("/"), request=request) as signed_out:
        index()
        assert any(isinstance(e, ui.html) and 'href="/sign-up"' in e.content and "data-market" in e.content
                   for e in signed_out.elements.values())
        sign_in()
        assert any(e.props.get("label") == "Username" for e in signed_out.elements.values())
        assert not any("tradesim-nav-button" in e.classes for e in signed_out.elements.values())

    storage["tradesim_account"] = list(accounts.register("TestTrader", "test-password-one"))
    with Client(ui.page("/"), request=request) as home:
        index()
        assert any(isinstance(e, ui.html) and 'href="/dashboard"' in e.content for e in home.elements.values())
        assert not any("tradesim-nav-button" in e.classes for e in home.elements.values())
    home.delete()
    with Client(ui.page("/"), request=request) as dashboard:
        show_dashboard()
        nav = {e.text: e for e in dashboard.elements.values() if "tradesim-nav-button" in e.classes}
        assert "Admin dashboard" not in nav
        next_day = next(e for e in dashboard.elements.values() if isinstance(e, ui.button) and e.text == "Next Day")
        click(dashboard, next_day)
        for name in ("Market", "Trade", "Portfolio", "Risk forecast", "Stock prediction", "Forecast vs actual", "Comparison", "Overview"):
            button = nav[name]
            assert dashboard.elements.get(button.id) is button
            click(dashboard, button)
            assert button.props.get("aria-current") == "page"
            assert sum(e.props.get("aria-current") == "page" for e in nav.values()) == 1
            if name in ("Overview", "Market"):
                end = next(e for e in dashboard.elements.values() if e.props.get("label") == "Data end date")
                assert end.value <= end.props["max"]
                assert any(isinstance(e, ui.button) and e.text == "Apply to simulation" for e in dashboard.elements.values())
            if name == "Stock prediction":
                target = next(e for e in dashboard.elements.values() if e.props.get("label") == "Prediction date")
                target.set_value("2029-01-02")
                chart = next(e for e in dashboard.elements.values() if isinstance(e, ui.plotly))
                payload = json.dumps(chart.props["options"])
                assert "Historical close" in payload and "Projected median" in payload
                assert "2029-01-02" in payload
                save = next(e for e in dashboard.elements.values()
                            if isinstance(e, ui.button) and e.text == "Save prediction")
                click(dashboard, save)
                click(dashboard, save)
                rows = accounts.saved_forecasts(storage["tradesim_account"][1])
                assert len(rows) == 1 and rows[0]["target"] == "2029-01-02"
                assert not accounts.saved_forecasts("another_profile")
        sign_out = next(e for e in dashboard.elements.values() if e.props.get("aria-label") == "Sign out")
        click(dashboard, sign_out)
        assert "tradesim_account" not in storage
        assert all(button.id not in dashboard.elements for button in nav.values())
    dashboard.delete()
    signed_out.delete()


def test_owner_dashboard_access_and_saved_records(tmp_path, monkeypatch):
    from main_gui import dashboard as show_dashboard
    from gui.views import admin
    from nicegui import json
    monkeypatch.setattr(state, "SAVE_DIR", str(tmp_path))
    storage = {}
    monkeypatch.setattr(type(app.storage), "user", PropertyMock(return_value=storage))
    member = accounts.register("Member", "example-test-pass")
    invite = accounts.create_owner_invite()
    with pytest.raises(ValueError):
        accounts.register("Guest", "example-test-pass", owner_code="wrong")
    owner = accounts.register("Owner", "example-test-pass", owner_code=invite)
    with pytest.raises(ValueError):
        accounts.register("Guest", "example-test-pass", owner_code=invite)
    with pytest.raises(ValueError):
        accounts.create_owner_invite()
    member_state = state.AppState("member_test", profile_id=member[1])
    member_state.save_state()
    storage["tradesim_account"] = list(member)
    with pytest.raises(PermissionError):
        admin.directory()
    with pytest.raises(PermissionError):
        admin.user_records("Owner")
    storage["tradesim_account"] = list(owner)
    request = Request({"type": "http", "path": "/", "headers": [], "session": {"id": "admin-test"},
                       "query_string": b""})
    with Client(ui.page("/"), request=request) as dashboard:
        show_dashboard()
        button = next(e for e in dashboard.elements.values()
                      if isinstance(e, ui.button) and e.text == "Admin dashboard")
        dashboard.handle_event({"id": button.id, "listener_id": next(iter(button._event_listeners)), "args": []})
        picker = next(e for e in dashboard.elements.values() if e.props.get("label") == "Find a registered user")
        picker.set_value("Member")
        assert any("Saved portfolio" in e.text for e in dashboard.elements.values() if isinstance(e, ui.label))
        assert len(admin.directory()) == 2
        assert admin.user_records("Owner")[1] is None
        assert "password_hash" not in json.dumps(picker.props["options"])
        storage.clear()
        with pytest.raises(PermissionError):
            admin.user_records("Member")
    dashboard.delete()
