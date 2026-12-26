"""
Unit tests for the local weather service (`sensor/weather_service.py`),
supersampled weather icons (`ui/icons.py`), and `WeatherBalloonCard` sidebar widget.
Runs 100% offline with mocked HTTP openers and Qt offscreen mode.
"""
from __future__ import annotations

import io
import json
import os
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from sensor.weather_service import (
    LocalWeather,
    WINDY_THRESHOLD_KMH,
    classify_weather_condition,
    fetch_local_weather,
    parse_geo_payload,
    parse_open_meteo_payload,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestWeatherService(unittest.TestCase):
    def test_classify_all_five_icon_categories(self):
        self.assertEqual(classify_weather_condition(0, 8.0)[0], "sun")
        self.assertEqual(classify_weather_condition(1, 12.0)[0], "sun")
        self.assertEqual(classify_weather_condition(2, 10.0)[0], "sun_cloud")
        self.assertEqual(classify_weather_condition(3, 10.0)[0], "cloud")
        self.assertEqual(classify_weather_condition(45, 5.0)[0], "cloud")
        self.assertEqual(classify_weather_condition(0, WINDY_THRESHOLD_KMH)[0], "wind")
        self.assertEqual(classify_weather_condition(2, 35.0)[0], "wind")
        # Rain takes priority even when wind is strong
        self.assertEqual(classify_weather_condition(61, 40.0)[0], "rain")
        self.assertEqual(classify_weather_condition(95, 50.0)[0], "rain")
        self.assertEqual(classify_weather_condition(51, 5.0)[0], "rain")

    def test_parse_geo_and_open_meteo_payloads(self):
        geo = parse_geo_payload({"success": True, "city": "São Paulo", "latitude": -23.55, "longitude": -46.63})
        self.assertEqual(geo, ("São Paulo", -23.55, -46.63))
        self.assertIsNone(parse_geo_payload({"success": False, "city": "Nowhere"}))
        self.assertIsNone(parse_geo_payload({"latitude": 999, "longitude": 0}))

        weather = parse_open_meteo_payload(
            {
                "current": {
                    "temperature_2m": 26.4,
                    "apparent_temperature": 28.1,
                    "weather_code": 2,
                    "wind_speed_10m": 12.5,
                }
            },
            city="São Paulo",
        )
        self.assertIsNotNone(weather)
        assert weather is not None
        self.assertEqual(weather.city, "São Paulo")
        self.assertAlmostEqual(weather.temp_c, 26.4, places=1)
        self.assertAlmostEqual(weather.feels_like_c, 28.1, places=1)
        self.assertEqual(weather.condition, "sun_cloud")

    def test_fetch_local_weather_with_fallback_and_offline(self):
        calls = []

        def _opener(req, timeout=5.0):
            url = req.full_url
            calls.append(url)
            if "ipwho.is" in url:
                raise OSError("primary geo unavailable")
            if "geojs.io" in url:
                return _FakeHTTPResponse({"city": "Curitiba", "latitude": "-25.43", "longitude": "-49.27"})
            if "open-meteo.com" in url:
                return _FakeHTTPResponse(
                    {
                        "current": {
                            "temperature_2m": 19.2,
                            "apparent_temperature": 18.0,
                            "weather_code": 63,
                            "wind_speed_10m": 16.0,
                        }
                    }
                )
            raise AssertionError(f"Unexpected URL: {url}")

        res = fetch_local_weather(timeout=2.0, opener=_opener)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.city, "Curitiba")
        self.assertEqual(res.condition, "rain")
        self.assertEqual(round(res.temp_c), 19)
        self.assertEqual(round(res.feels_like_c), 18)
        self.assertEqual(len(calls), 3)

        # Offline fallback returns None silently
        def _offline_opener(req, timeout=5.0):
            raise OSError("offline")

        self.assertIsNone(fetch_local_weather(timeout=1.0, opener=_offline_opener))


class TestWeatherIconsAndWidget(unittest.TestCase):
    def test_generate_weather_icons_light_and_dark(self):
        from ui.icons import generate_shenanigans_tab_icon_pil, generate_weather_icons_pil

        for dark in (False, True):
            icons = generate_weather_icons_pil(size=(38, 28), scale=2, dark_mode=dark)
            self.assertEqual(set(icons.keys()), {"sun", "sun_cloud", "cloud", "wind", "rain"})
            for key, img in icons.items():
                self.assertEqual(img.mode, "RGBA", msg=f"{key} icon must be RGBA")
                self.assertEqual(img.size, (76, 56), msg=f"{key} icon size mismatch")
                self.assertIsNotNone(img.getbbox(), msg=f"{key} icon must not be blank")

            sh_act, sh_inact = generate_shenanigans_tab_icon_pil(size=(18, 18), scale=2, dark_mode=dark)
            for label, sh_img in (("act", sh_act), ("inact", sh_inact)):
                self.assertEqual(sh_img.mode, "RGBA", msg=f"shenanigans {label} icon must be RGBA")
                self.assertEqual(sh_img.size, (36, 36), msg=f"shenanigans {label} size mismatch")
                self.assertIsNotNone(sh_img.getbbox(), msg=f"shenanigans {label} must not be blank")

    def test_weather_balloon_opt_in_under_shenanigans_tab(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from sensor.config_manager import DEFAULT_CONFIG
        from ui.gui_qt import LegacySensorQtGUI

        self.assertIs(DEFAULT_CONFIG["show_local_weather"], False)

        app = QApplication.instance() or QApplication([])
        win = LegacySensorQtGUI(auto_discover=False)
        orig_flag = bool(win.cfg.get("show_local_weather", False))
        try:
            # Ensure clean default OFF state: balloon hidden & location/weather fetch strictly blocked
            win.cfg["show_local_weather"] = False
            win.weather_balloon.setVisible(False)
            win.settings_page.set_local_weather_checked(False)
            win._is_fetching_weather = False

            self.assertTrue(hasattr(win, "weather_balloon"))
            self.assertTrue(hasattr(win, "btn_settings"))
            self.assertTrue(win.weather_balloon.isHidden())
            self.assertEqual(win.settings_page.TAB_ORDER, ("general", "experimental", "shenanigans", "about"))
            self.assertIn("Shenanigans", win.settings_page.btn_tab_shenanigans.text())
            self.assertFalse(win.settings_page.chk_local_weather.isChecked())

            layout = win.sidebar_frame.layout()
            idx_weather = layout.indexOf(win.weather_balloon)
            idx_settings = layout.indexOf(win.btn_settings)
            self.assertGreaterEqual(idx_weather, 0)
            self.assertGreater(idx_settings, idx_weather)

            # Calling refresh while disabled must NOT start any location/weather fetch
            win._refresh_weather_async(manual=True)
            self.assertFalse(win._is_fetching_weather)

            # Toggling ON in Settings -> Shenanigans reveals the balloon and triggers the fetch only then
            fetch_calls = []
            win._refresh_weather_async = lambda manual=False: fetch_calls.append(bool(manual))
            win._save_settings = lambda: None
            win.settings_page.chk_local_weather.setChecked(True)
            app.processEvents()
            self.assertTrue(win.cfg["show_local_weather"])
            self.assertFalse(win.weather_balloon.isHidden())
            self.assertEqual(fetch_calls, [True])

            sample = LocalWeather(
                city="Belo Horizonte",
                temp_c=27.6,
                feels_like_c=29.2,
                condition="sun",
                wind_kmh=9.0,
                weather_code=0,
                description="Sunny",
            )
            win._on_weather_updated(sample)
            self.assertEqual(win.weather_balloon.lbl_city.text(), "Belo Horizonte")
            self.assertEqual(win.weather_balloon.lbl_temp.text(), "28°C")
            self.assertEqual(win.weather_balloon.lbl_feels.text(), "Feels like 29°C")
            self.assertEqual(win.weather_balloon._condition, "sun")

            # Theme toggle preserves balloon and Shenanigans tab cleanly
            win._apply_theme(True)
            win._apply_theme(False)

            # Offline state renders cleanly
            win._on_weather_updated(None)
            self.assertEqual(win.weather_balloon.lbl_temp.text(), "--°C")
            self.assertIn("Offline", win.weather_balloon.lbl_feels.text())

            # Toggling OFF hides the balloon immediately without another fetch
            win.settings_page.chk_local_weather.setChecked(False)
            app.processEvents()
            self.assertFalse(win.cfg["show_local_weather"])
            self.assertTrue(win.weather_balloon.isHidden())
            self.assertEqual(fetch_calls, [True])
        finally:
            win.cfg["show_local_weather"] = orig_flag
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
