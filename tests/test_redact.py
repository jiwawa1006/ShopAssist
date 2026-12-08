from shopassist.redact import find_sensitive, redact


def test_nfr04_masks_card_formats_even_when_attached_to_chinese_text():
    for raw in ("卡號4111111111111111", "卡號 4111 1111 1111 1111", "卡號4111-1111-1111-1111"):
        masked = redact(raw)
        assert "4111" not in masked
        assert "[卡號已遮蔽]" in masked
        assert "card" in find_sensitive(raw)


def test_nfr04_masks_labeled_secrets_and_personal_identifiers():
    raw = "密碼: Abc123，CVV 123，手機 0912-345-678，Email alan@example.com，身分證 A123456789"
    masked = redact(raw)

    assert "Abc123" not in masked
    assert "123" not in masked
    assert "0912" not in masked
    assert "alan@example.com" not in masked
    assert "A123456789" not in masked
    assert set(find_sensitive(raw)) == {"secret", "id", "phone", "email"}


def test_nfr04_does_not_mask_a_password_help_question_or_mistake_phone_for_card():
    assert redact("忘記密碼怎麼辦") == "忘記密碼怎麼辦"
    assert "card" not in find_sensitive("聯絡電話 0912345678")
