"""When an OCR reading may replace a page's own text layer (pdfmux.ocr_accept)."""

from __future__ import annotations

import pytest

from pdfmux.ocr_accept import (
    DEFAULT_MIN_TEXT_RECALL,
    kept_text_layer_note,
    min_text_recall,
    ocr_may_replace,
    text_layer_is_readable,
    unread_scripts,
)

KOREAN = "분기별 매출 보고서 — 서울 본사\n담당: 김민수 부장 (재무팀)"
# What RapidOCR's default (Chinese + Latin) models return for the page above,
# plus the caption printed inside the page's picture.
WRONG_SCRIPT = "：早（）\nFigure 1. Revenue by region, 2026\nSeoul 1,250 Busan 840"
ENGLISH = "Quarterly revenue report, Seoul office\nOwner: Minsu Kim, finance team"


@pytest.fixture(autouse=True)
def _default_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PDFMUX_OCR_MIN_TEXT_RECALL", raising=False)


class TestUnreadScripts:
    def test_korean_layer_read_as_chinese_is_refused(self) -> None:
        assert unread_scripts(KOREAN, WRONG_SCRIPT) == ("HANGUL",)
        assert not ocr_may_replace(KOREAN, WRONG_SCRIPT)

    def test_same_script_superset_is_accepted(self) -> None:
        ocr = ENGLISH + "\nFigure 1. Revenue by region, 2026"
        assert unread_scripts(ENGLISH, ocr) == ()
        assert ocr_may_replace(ENGLISH, ocr)

    def test_ocr_mistakes_in_the_same_script_are_tolerated(self) -> None:
        ocr = "Quartery revenve rep0rt, Seou1 office\n0wner: Minsu Kirn, finance tearn"
        assert ocr_may_replace(ENGLISH, ocr)

    def test_case_and_accents_do_not_count_as_misses(self) -> None:
        layer = "Résumé détaillé des opérations financières"
        assert ocr_may_replace(layer, "RESUME DETAILLE DES OPERATIONS FINANCIERES")

    def test_korean_read_correctly_is_accepted(self) -> None:
        assert ocr_may_replace(KOREAN, KOREAN + "\n그림 1. 지역별 매출")

    def test_each_script_is_checked_separately(self) -> None:
        layer = "Seoul office report\n분기별 매출 보고서 서울 본사"
        assert unread_scripts(layer, "Seoul office report\n：早（）") == ("HANGUL",)

    def test_arabic_layer_read_as_latin_noise_is_refused(self) -> None:
        layer = "تقرير الإيرادات الفصلية لمكتب دبي"
        assert unread_scripts(layer, "J1 ,bL_s Figure 1 Revenue 2026") == ("ARABIC",)

    def test_too_few_letters_to_judge(self) -> None:
        # Five Hangul letters: below the floor, so OCR is not held to them.
        assert unread_scripts("매출 보고서 2026 1,250 840 410", "2026 1,250 840 410 Revenue") == ()

    def test_digits_and_punctuation_are_ignored(self) -> None:
        assert unread_scripts("2026-01-01  1,250.00  840.00  (410.00)", "anything at all") == ()

    @pytest.mark.parametrize(
        "layer",
        [
            "���� ��� �����",
            "(cid:12)(cid:48)(cid:7)(cid:19) (cid:3)(cid:88)",
            " ",
        ],
    )
    def test_unreadable_layer_is_not_protected(self, layer: str) -> None:
        assert not text_layer_is_readable(layer)
        assert unread_scripts(layer, "The text OCR actually read from the page") == ()

    def test_empty_layer_is_not_protected(self) -> None:
        assert not text_layer_is_readable("  \n ")
        assert ocr_may_replace("", "anything")


class TestThreshold:
    def test_default(self) -> None:
        assert min_text_recall() == DEFAULT_MIN_TEXT_RECALL == 0.5

    def test_zero_turns_the_check_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PDFMUX_OCR_MIN_TEXT_RECALL", "0")
        assert unread_scripts(KOREAN, WRONG_SCRIPT) == ()

    def test_stricter_threshold(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ocr = "Quarterly revenue"  # about half of the letters of ENGLISH
        assert ocr_may_replace("Quarterly revenue report office", ocr)
        monkeypatch.setenv("PDFMUX_OCR_MIN_TEXT_RECALL", "0.95")
        assert unread_scripts("Quarterly revenue report office", ocr) == ("LATIN",)

    @pytest.mark.parametrize("bad", ["abc", "-1", "1.5", " "])
    def test_invalid_falls_back(self, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
        monkeypatch.setenv("PDFMUX_OCR_MIN_TEXT_RECALL", bad)
        assert min_text_recall() == DEFAULT_MIN_TEXT_RECALL


class TestNote:
    def test_names_the_page_and_script(self) -> None:
        note = kept_text_layer_note(2, ("HANGUL",))
        assert note.startswith("Page 3: OCR could not read this page's Hangul text")
        assert "text layer was kept" in note
        assert "pictures on this page may be missing" in note

    def test_several_scripts(self) -> None:
        assert "Arabic and Chinese or Japanese (CJK) text" in kept_text_layer_note(
            0, ("ARABIC", "CJK")
        )
