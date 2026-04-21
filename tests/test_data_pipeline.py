from unittest.mock import patch


class TestDataPipeline:
    def test_validate_message_valid(self):
        from edgechat.data.pipeline import validate_message

        assert validate_message({"role": "user", "content": "Hello"}) is True
        assert validate_message({"role": "system", "content": "Be helpful"}) is True
        assert validate_message({"role": "assistant", "content": "Hi"}) is True

    def test_validate_message_invalid(self):
        from edgechat.data.pipeline import validate_message

        assert validate_message({"content": "Hello"}) is False
        assert validate_message({"role": "user"}) is False
        assert validate_message({"role": "invalid", "content": "test"}) is False
        assert validate_message({"role": "user", "content": ""}) is False

    def test_write_shards(self, tmp_path):
        from edgechat.data.pipeline import write_shards

        data = [{"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]} for _ in range(10)]
        paths = write_shards(data, str(tmp_path), num_shards=3)
        assert len(paths) == 3
        for p in paths:
            assert p.exists()

    @patch("edgechat.data.pipeline._load_dataset")
    def test_extract_conversations_chatml(self, mock_load):
        from edgechat.data.pipeline import _extract_conversations

        item = {
            "conversations": [
                {"from": "user", "value": "Hello"},
                {"from": "assistant", "value": "Hi"},
            ]
        }
        result = _extract_conversations(item, "chatml")
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"

    def test_extract_conversations_alpaca(self):
        from edgechat.data.pipeline import _extract_conversations

        item = {"instruction": "Write code", "output": "print('hello')"}
        result = _extract_conversations(item, "alpaca")
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
