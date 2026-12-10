import pytest

from tsa.text.normalize import normalize, number_to_words, ordinal_to_words


@pytest.mark.parametrize(
    "raw, expected",
    [
        # Turkish casefold: dotted/dotless i must not collapse
        ("İstanbul IŞIK", "istanbul ışık"),
        ("IRAK", "ırak"),
        # apostrophe before suffixes joins, so "Gazze'ye" == "Gazzeye" on both sides
        ("Gazze'ye", "gazzeye"),
        ("Ankara’da", "ankarada"),
        # circumflex folding
        ("kâğıt hâlâ", "kağıt hala"),
        # punctuation and dashes become spaces, whitespace collapses
        ("Merhaba,   dünya!", "merhaba dünya"),
        ("yer -açık söylüyorum- ", "yer açık söylüyorum"),
        # notes in brackets or parentheses, such as applause, are dropped
        ("teşekkür ederim (sıralardan alkışlar)", "teşekkür ederim"),
        ("[gülüşmeler] evet", "evet"),
        # numbers are verbalized so digit and word outputs compare equal
        ("2024 yılı", "iki bin yirmi dört yılı"),
        ("2024'te", "iki bin yirmi dörtte"),
        ("5'inci madde", "beşinci madde"),
        ("%40 oranında", "yüzde kırk oranında"),
        ("1.500.000 kişi", "bir milyon beş yüz bin kişi"),
        ("3,5 puan", "üç virgül beş puan"),
        ("3,05", "üç virgül sıfır beş"),
        ("", ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "n, words",
    [
        (0, "sıfır"),
        (7, "yedi"),
        (11, "on bir"),
        (100, "yüz"),
        (101, "yüz bir"),
        (999, "dokuz yüz doksan dokuz"),
        (1000, "bin"),
        (1001, "bin bir"),
        (2000, "iki bin"),
        (1_000_000, "bir milyon"),
        (2_500_000_000, "iki milyar beş yüz milyon"),
    ],
)
def test_number_to_words(n, words):
    assert number_to_words(n) == words


def test_normalize_is_idempotent():
    text = "Ankara'da 15 Temmuz 2016'da %3,5 (Alkışlar) İYİ Günler’in kâğıdı"
    once = normalize(text)
    assert normalize(once) == once


def test_no_combining_dot_survives_casefold():
    assert "̇" not in normalize("İİİ")


@pytest.mark.parametrize(
    "n, words",
    [
        (1, "birinci"),
        (2, "ikinci"),
        (3, "üçüncü"),
        (4, "dördüncü"),
        (6, "altıncı"),
        (9, "dokuzuncu"),
        (10, "onuncu"),
        (14, "on dördüncü"),
        (18, "on sekizinci"),
        (40, "kırkıncı"),
        (60, "altmışıncı"),
        (100, "yüzüncü"),
        (1000, "bininci"),
    ],
)
def test_ordinal_to_words(n, words):
    assert ordinal_to_words(n) == words


@pytest.mark.parametrize(
    "raw, v1, v2",
    [
        # the TDK ordinal period: v1 reads it as a cardinal
        ("3. madde yürürlüğe girer.", "üç madde yürürlüğe girer", "üçüncü madde yürürlüğe girer"),
        ("18. yüzyıl", "on sekiz yüzyıl", "on sekizinci yüzyıl"),
        # a dotted date: v1 takes 10.192 for a thousands group and glues the 3 on
        (
            "29.10.1923 tarihinde",
            "yirmi dokuz on bin yüz doksan ikiüç tarihinde",
            "yirmi dokuz on bin dokuz yüz yirmi üç tarihinde",
        ),
        # unchanged in v2: a number at the end of a sentence, thousands groups, the apostrophe ordinal
        ("Sonuç 3. Sonra", "sonuç üç sonra", "sonuç üç sonra"),
        ("1.500.000 kişi", "bir milyon beş yüz bin kişi", "bir milyon beş yüz bin kişi"),
        ("5'inci madde", "beşinci madde", "beşinci madde"),
    ],
)
def test_tr_norm_v2_fixes_ordinals_and_dotted_dates(raw, v1, v2):
    assert normalize(raw) == v1
    assert normalize(raw, "tr-norm-v2") == v2
