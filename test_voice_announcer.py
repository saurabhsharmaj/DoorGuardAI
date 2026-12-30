import base64
import unittest
from unittest.mock import patch

import voice_announcer


class VoiceAnnouncerTests(unittest.TestCase):
    def test_windows_announcement_encodes_spoken_text_before_powershell(self):
        message = "A'B check-in"
        with patch.object(voice_announcer.subprocess, "run") as run:
            voice_announcer._speak_with_windows(message)

        args = run.call_args.args[0]
        script = base64.b64decode(args[-1]).decode("utf-16le")
        encoded_message = script.split("FromBase64String('", 1)[1].split("')", 1)[0]
        self.assertEqual(base64.b64decode(encoded_message).decode("utf-8"), message)
        self.assertEqual(args[0], "powershell.exe")

    def test_espeak_receives_announcement_as_a_single_argument(self):
        message = "Unknown person detected"
        with (
            patch.object(voice_announcer.shutil, "which", return_value="espeak.exe"),
            patch.object(voice_announcer.subprocess, "run") as run,
        ):
            voice_announcer._speak_with_espeak(message)

        self.assertEqual(run.call_args.args[0][-1], message)
        self.assertTrue(run.call_args.kwargs["check"])


if __name__ == "__main__":
    unittest.main()
