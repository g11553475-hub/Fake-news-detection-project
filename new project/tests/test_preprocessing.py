from src.preprocessing import clean_text

def test_clean_text_removes_url_and_html():
    result = clean_text("<p>Hello</p> visit https://example.com today")
    assert "hello" in result
    assert "example.com" not in result
    assert "<p>" not in result

def test_clean_text_handles_none():
    assert clean_text(None) == ""
