"""
Tests for src/duration_predictor.py
Covers: calculate_remaining_lengths, PositionalEncoding, SpeechLengthPredictor
"""
import pytest
import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from duration_predictor import (
    calculate_remaining_lengths,
    PositionalEncoding,
    SpeechLengthPredictor,
)


# ──────────────────────────────────────────────
# calculate_remaining_lengths
# ──────────────────────────────────────────────

class TestCalculateRemainingLengths:
    def test_basic_output_shape(self):
        mel_lengths = torch.tensor([4, 3, 2])
        result = calculate_remaining_lengths(mel_lengths)
        assert result.shape == (3, 4), f"Expected (3,4), got {result.shape}"

    def test_values_non_negative(self):
        mel_lengths = torch.tensor([5, 3])
        result = calculate_remaining_lengths(mel_lengths)
        assert (result >= 0).all(), "All values should be non-negative"

    def test_single_element(self):
        mel_lengths = torch.tensor([1])
        result = calculate_remaining_lengths(mel_lengths)
        # For length=1: (1-1) - 0 = 0
        assert result.shape == (1, 1)
        assert result[0, 0].item() == 0

    def test_uniform_lengths(self):
        mel_lengths = torch.tensor([3, 3, 3])
        result = calculate_remaining_lengths(mel_lengths)
        # row: [2, 1, 0]
        expected = torch.tensor([[2, 1, 0], [2, 1, 0], [2, 1, 0]])
        assert torch.equal(result, expected)

    def test_decreasing_values_in_each_row(self):
        mel_lengths = torch.tensor([5])
        result = calculate_remaining_lengths(mel_lengths)
        row = result[0]
        # Should be strictly decreasing (non-increasing) ending at 0
        for i in range(len(row) - 1):
            assert row[i] >= row[i + 1], "Values should be non-increasing"
        assert row[-1].item() == 0

    def test_mixed_lengths_clamp(self):
        mel_lengths = torch.tensor([4, 2])
        result = calculate_remaining_lengths(mel_lengths)
        # Second row: [1, 0, 0, 0] (clamped at 0)
        assert result[1, 2].item() == 0
        assert result[1, 3].item() == 0

    def test_device_cpu(self):
        mel_lengths = torch.tensor([3, 2])
        result = calculate_remaining_lengths(mel_lengths)
        assert result.device.type == "cpu"


# ──────────────────────────────────────────────
# PositionalEncoding
# ──────────────────────────────────────────────

class TestPositionalEncoding:
    def test_output_shape_matches_input(self):
        pe = PositionalEncoding(hidden_dim=64)
        x = torch.zeros(2, 10, 64)
        out = pe(x)
        assert out.shape == x.shape

    def test_does_not_modify_in_place(self):
        pe = PositionalEncoding(hidden_dim=32)
        x = torch.ones(1, 5, 32)
        x_clone = x.clone()
        out = pe(x)
        # Input tensor should not be modified (pe returns x + pe, which is a new tensor)
        assert torch.equal(x, x_clone)

    def test_pe_adds_nonzero(self):
        pe = PositionalEncoding(hidden_dim=16)
        x = torch.zeros(1, 8, 16)
        out = pe(x)
        assert not torch.all(out == 0), "PE should add non-zero values"

    def test_different_seq_lengths(self):
        pe = PositionalEncoding(hidden_dim=32)
        for seq_len in [1, 16, 128]:
            x = torch.zeros(2, seq_len, 32)
            out = pe(x)
            assert out.shape == (2, seq_len, 32)

    def test_large_max_len(self):
        pe = PositionalEncoding(hidden_dim=64, max_len=512)
        x = torch.zeros(1, 100, 64)
        out = pe(x)
        assert out.shape == (1, 100, 64)


# ──────────────────────────────────────────────
# SpeechLengthPredictor
# ──────────────────────────────────────────────

class TestSpeechLengthPredictor:
    @pytest.fixture
    def small_model(self):
        return SpeechLengthPredictor(
            vocab_size=50,
            n_mel=20,
            hidden_dim=32,
            n_text_layer=1,
            n_cross_layer=1,
            n_head=4,
            output_dim=1,
        )

    def test_forward_output_shape(self, small_model):
        B, L_text, L_mel, n_mel = 2, 8, 12, 20
        text_ids = torch.randint(0, 50, (B, L_text))
        mel = torch.randn(B, L_mel, n_mel)
        out = small_model(text_ids, mel)
        assert out.shape == (B, L_mel), f"Expected ({B},{L_mel}), got {out.shape}"

    def test_forward_batch_size_1(self, small_model):
        text_ids = torch.randint(0, 50, (1, 5))
        mel = torch.randn(1, 7, 20)
        out = small_model(text_ids, mel)
        assert out.shape == (1, 7)

    def test_parameters_exist(self, small_model):
        params = list(small_model.parameters())
        assert len(params) > 0

    def test_no_nan_in_output(self, small_model):
        text_ids = torch.randint(0, 50, (2, 6))
        mel = torch.randn(2, 10, 20)
        out = small_model(text_ids, mel)
        assert not torch.isnan(out).any(), "Output should not contain NaN"

    def test_text_padding_idx(self, small_model):
        # Padding token is vocab_size index
        text_ids = torch.full((1, 5), 50)  # all padding
        mel = torch.randn(1, 4, 20)
        out = small_model(text_ids, mel)
        assert out.shape == (1, 4)

    def test_grad_flows(self, small_model):
        text_ids = torch.randint(0, 50, (2, 5))
        mel = torch.randn(2, 6, 20, requires_grad=True)
        out = small_model(text_ids, mel)
        loss = out.sum()
        loss.backward()
        assert mel.grad is not None

    def test_different_output_dims(self):
        model = SpeechLengthPredictor(
            vocab_size=30, n_mel=16, hidden_dim=16, n_text_layer=1,
            n_cross_layer=1, n_head=4, output_dim=5
        )
        text_ids = torch.randint(0, 30, (2, 4))
        mel = torch.randn(2, 6, 16)
        out = model(text_ids, mel)
        # output_dim=5 but predictor squeezes last dim only if dim=1
        # with output_dim=5, squeeze(-1) won't remove anything → shape (2,6,5)
        assert out.shape[0] == 2
        assert out.shape[1] == 6
