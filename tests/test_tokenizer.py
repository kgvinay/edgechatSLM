from unittest.mock import MagicMock, patch


class TestTokenizerRoundtrip:
    @patch("edgechat.model.tokenizer.AutoTokenizer")
    def test_tokenize_decode_roundtrip(self, mock_auto_tokenizer):
        from edgechat.model.tokenizer import tokenize_decode_roundtrip

        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.return_value = [1, 2, 3, 4]
        mock_tokenizer.decode.return_value = "Hello world"

        result = tokenize_decode_roundtrip(mock_tokenizer, "Hello world")
        mock_tokenizer.encode.assert_called_once_with("Hello world", add_special_tokens=False)
        mock_tokenizer.decode.assert_called_once_with([1, 2, 3, 4], skip_special_tokens=False)
        assert result == "Hello world"


class TestSpecialTokens:
    def test_default_special_tokens_present(self):
        from edgechat.model.tokenizer import TokenizerConfig

        config = TokenizerConfig()
        tokens = config.special_tokens
        assert "bos_token" in tokens
        assert "eos_token" in tokens
        assert "pad_token" in tokens
        assert "im_start" in tokens
        assert "im_end" in tokens

    def test_special_token_values(self):
        from edgechat.model.tokenizer import TokenizerConfig

        config = TokenizerConfig()
        tokens = config.special_tokens
        assert tokens["bos_token"] == "<|bos|>"
        assert tokens["eos_token"] == "<|eos|>"
        assert tokens["pad_token"] == "<|pad|>"
        assert tokens["im_start"] == "<|im_start|>"
        assert tokens["im_end"] == "<|im_end|>"
