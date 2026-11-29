import unittest
from unittest.mock import Mock, patch

from mach_bhb_seeder.folder_seeder import SeederConfig, send_text_to_api


class MachBhbSeederTest(unittest.TestCase):
    def test_validation_error_is_reported_without_retry(self):
        config = SeederConfig(
            api_base_url="http://127.0.0.1:8000",
            api_path="/meinERP/machSpecific/index",
            max_workers=1,
            api_timeout_seconds=1,
            api_wait_seconds=1,
            request_max_attempts=6,
            request_backoff_cap_seconds=1,
            abort_after_consecutive_failures=0,
            max_file_size_bytes=100,
        )
        response = Mock(status_code=422, text='{"detail":"Empty or incomplete table at line 22"}')
        with patch("mach_bhb_seeder.folder_seeder.requests.post", return_value=response) as post:
            success, error = send_text_to_api("text", "document.adoc", config)

        self.assertFalse(success)
        self.assertIn("Empty or incomplete table at line 22", error)
        self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
