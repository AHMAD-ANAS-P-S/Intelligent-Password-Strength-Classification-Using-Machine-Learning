"""Automated tests for the privacy-safe Flask app (AI-ML-085)."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from app import SAMPLE_CSV_PATH, app, mask_password


class PasswordStrengthAppTest(unittest.TestCase):
    def setUp(self) -> None:
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_index_and_privacy_headers(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("no-store", resp.headers.get("Cache-Control", ""))
        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
        html = resp.get_data(as_text=True)
        self.assertIn("passwordInput", html)
        self.assertIn("toggleVisibility", html)
        self.assertIn("Batch CSV Audit", html)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("rf", data["models_loaded"])

    def test_predict_weak_gives_specific_tip_and_no_echo(self) -> None:
        secret = "ab12Z"  # length 5 -> needs 3 more to reach Medium (8+)
        resp = self.client.post("/api/predict", json={"password": secret, "model": "rf"})
        self.assertEqual(resp.status_code, 200)
        raw_body = resp.get_data(as_text=True)
        self.assertNotIn(secret, raw_body)

        data = resp.get_json()
        self.assertEqual(data["strength"], "Weak")
        self.assertAlmostEqual(sum(data["probabilities"].values()), 1.0, places=3)
        self.assertTrue(any("Add 3 more characters" in tip for tip in data["tips"]))
        self.assertEqual(data["features"]["length"], 5)

    def test_predict_medium_and_strong_both_models(self) -> None:
        for model_key in ("rf", "lr"):
            med = "AlphaNum99"  # length 10 -> needs 4 more for Strong
            r_med = self.client.post("/api/predict", json={"password": med, "model": model_key})
            self.assertEqual(r_med.status_code, 200)
            self.assertNotIn(med, r_med.get_data(as_text=True))
            d_med = r_med.get_json()
            self.assertEqual(d_med["strength"], "Medium")
            self.assertTrue(any("Add 4 more characters" in tip for tip in d_med["tips"]))

            strong = "Cedar&Lantern#2026"  # length 18
            r_str = self.client.post("/api/predict", json={"password": strong, "model": model_key})
            self.assertEqual(r_str.status_code, 200)
            self.assertNotIn(strong, r_str.get_data(as_text=True))
            self.assertEqual(r_str.get_json()["strength"], "Strong")

    def test_predict_empty_returns_400(self) -> None:
        resp = self.client.post("/api/predict", json={"password": ""})
        self.assertEqual(resp.status_code, 400)

    def test_masking_rules(self) -> None:
        self.assertEqual(mask_password("a"), "*")
        self.assertEqual(mask_password("abc"), "***")
        self.assertEqual(mask_password("abcde"), "a****")
        self.assertEqual(mask_password("=secret!9"), "********9")
        self.assertNotIn("secret", mask_password("mysecretpassword"))

    def test_sample_csv_download(self) -> None:
        self.assertTrue(SAMPLE_CSV_PATH.exists())
        resp = self.client.get("/sample-csv")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("attachment", resp.headers.get("Content-Disposition", ""))
        resp.close()

    def test_batch_audit_masks_all_passwords_and_skips_bad_lines(self) -> None:
        csv_bytes = (
            b"password\n"
            b"Xy12\n"
            b"MidPass2026\n"
            b"bad,extra,column,row\n"
            b"River&Stone!9042\n"
        )
        raw_secrets = ["Xy12", "MidPass2026", "River&Stone!9042"]

        resp = self.client.post(
            "/api/audit",
            data={"file": (io.BytesIO(csv_bytes), "audit.csv"), "model": "rf"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body_text = resp.get_data(as_text=True)
        for sec in raw_secrets:
            self.assertNotIn(sec, body_text)

        data = resp.get_json()
        self.assertEqual(data["summary"]["total_audited"], 3)
        self.assertEqual(data["summary"]["bad_lines_skipped"], 1)
        self.assertEqual(data["summary"]["counts"], {"Weak": 1, "Medium": 1, "Strong": 1})
        self.assertIn("masked_password", data["csv_content"])

    def test_batch_audit_with_sample_batch_csv_download(self) -> None:
        raw_bytes = SAMPLE_CSV_PATH.read_bytes()
        resp = self.client.post(
            "/api/audit?format=csv",
            data={"file": (io.BytesIO(raw_bytes), "sample_batch.csv"), "model": "rf"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("password_audit_results.csv", resp.headers.get("Content-Disposition", ""))
        out_csv = resp.get_data(as_text=True)
        lines = [ln for ln in out_csv.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 16)  # 1 header + 15 made-up rows
        # Confirm made-up sample passwords do not appear in clear text
        for line in raw_bytes.decode("utf-8").splitlines()[1:]:
            if len(line) >= 4:
                self.assertNotIn(line, out_csv)


if __name__ == "__main__":
    unittest.main(verbosity=2)
