"""The fixed 82-case evaluation set used for ByteForge tokenizer analysis."""

from __future__ import annotations

# Keep these inputs fixed across tokenizer comparisons. Group names preserve the
# categories from the original evaluation; benchmark summaries also aggregate
# them into Arabic, English, mixed, Unicode, and edge-case groups.
REFERENCE_CASES: tuple[tuple[str, str], ...] = (
    ("ar_short", "أين أقرب محطة مترو؟"),
    ("ar_short", "سأعود بعد قليل، انتظرني هنا."),
    ("ar_short", "هل وصل البريد الإلكتروني؟"),
    (
        "ar_long",
        "في صباح يوم هادئ، خرجت مريم إلى السوق القريب لشراء الخبز والخضروات. "
        "قابلت جارتها في الطريق وتحدثتا عن العمل والدراسة والطقس، ثم عادتا إلى "
        "المنزل قبل الظهيرة.",
    ),
    (
        "ar_long",
        "تعمل المكتبة العامة على تنظيم أنشطة جديدة للأطفال والطلاب. يمكن للزوار "
        "استعارة الكتب واستخدام أجهزة الحاسوب والمشاركة في ورش القراءة والكتابة "
        "طوال الأسبوع.",
    ),
    ("ar_egyptian", "إزيك؟ عامل إيه النهارده؟"),
    ("ar_egyptian", "ممكن تبعتلي العنوان لما تفضى؟"),
    ("ar_egyptian", "أنا رايح أجيب قهوة ونرجع نكمل الشغل."),
    ("ar_numbers_punct", "القاهرة، ١٥ مارس ٢٠٢٦: يبدأ الاجتماع الساعة 09:45 صباحاً."),
    ("ar_numbers_punct", "السعر ١٬٢٥٠٫٥٠ جنيه (شامل الضريبة ١٤٪). رقم الطلب: #73194."),
    ("ar_diacritics", "السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ."),
    ("ar_diacritics", "يَكْتُبُ الطَّالِبُ دَرْسًا جَدِيدًا."),
    ("ar_unseen", "تتطلب الخوارزمية التكيفية معايرة احتمالية قبل النشر التجريبي."),
    ("ar_unseen", "تتباين المصطلحات الاصطلاحية بين اللهجات والسياقات المهنية."),
    ("en_short", "Where is the nearest station?"),
    ("en_short", "I'll be there in a minute."),
    ("en_short", "Could you send that over?"),
    (
        "en_long",
        "The neighborhood had changed gradually over the years. An old bakery "
        "became a bookshop, the empty lot turned into a small garden, and the "
        "bus stop gained a shelter. Yet the corner café remained exactly where "
        "it had always been, serving strong coffee to people who were in no "
        "particular hurry. On warm evenings, neighbors gathered outside and "
        "traded stories about work, family, and the plans they hoped to pursue "
        "next.",
    ),
    (
        "en_long",
        "A reliable software release depends on more than a successful build. "
        "Teams review changes, run automated checks, inspect logs, and prepare "
        "a rollback plan before deployment. Clear ownership and careful "
        "communication help engineers respond quickly when an unexpected "
        "problem appears.",
    ),
    ("en_common", "Thank you for taking the time to help me. I really appreciate it."),
    ("en_common", "At the end of the day, we'll figure it out together."),
    ("en_common", "How are you doing? I hope everything is going well."),
    (
        "en_rare",
        "The sesquipedalian lexicographer catalogued idiosyncratic, lachrymose "
        "expressions.",
    ),
    (
        "en_rare",
        "A floccinaucinihilipilification is an unusually long and uncommon word.",
    ),
    (
        "en_rare",
        "Her circumlocution obscured the antediluvian, crepuscular phenomenon.",
    ),
    (
        "en_technical",
        "The asynchronous serialization pipeline applies backpressure during "
        "distributed transaction recovery.",
    ),
    (
        "en_technical",
        "A transformer-based tokenizer handles subword regularization, cache "
        "invalidation, and deterministic checkpoint restoration.",
    ),
    (
        "en_technical",
        "Microservices communicate through idempotent APIs with schema "
        "evolution and observability instrumentation.",
    ),
    ("en_contractions", "don't wouldn't it's we've they've she's I'd you've shouldn't"),
    (
        "en_contractions",
        "It isn't what I'd expected; you're sure they haven't changed it?",
    ),
    ("en_case", "Tokenizer TOKENIZER tokenizer Tokenizer tokenizer"),
    ("en_case", "API Api api HTTP http Http ByteForge byteforge BYTEFORGE"),
    ("en_punctuation", "Wait... really?! (yes/no) — maybe; let's see: [a], {b}, <c>."),
    ("en_punctuation", "No.  No?\tNo!\nNo—no; no/no..."),
    (
        "en_numbers",
        "On 2026-12-12, it cost $1,249.95 (£980.00; €1.234,50).",
    ),
    ("en_numbers", "The sensor reads -18.625 °C ± 0.02, over 3.7 × 10^5 ms."),
    ("en_urls_paths", "https://docs.example.dev/api/v2/search?q=byte_pair&lang=en"),
    ("en_urls_paths", "Contact dev+tokenizer@example.org or ops@example.co.uk."),
    (
        "en_urls_paths",
        r"C:\Users\alex\projects\byteforge\src\byteforge\trainer.py",
    ),
    (
        "en_code",
        "def merge_pairs(tokens: list[int], rank: int) -> list[int]:\n"
        "    return [token for token in tokens if token >= rank]\n",
    ),
    (
        "en_code",
        "class IncrementalPairCounter: cache_hits = 0; def update(self, left, "
        "right): ...",
    ),
    (
        "en_code",
        "HTTPResponse(status_code=200, headers={'content-type': 'application/json'})",
    ),
    (
        "en_unseen",
        "Quantum-resistant cryptographic attestation revalidates federated "
        "credentials.",
    ),
    (
        "en_unseen",
        "Paleobotanists reconstructed palaeoclimatic variability from "
        "sedimentary biomarkers.",
    ),
    ("mix_switch", "موعدنا tomorrow at 7:30 near the new library."),
    ("mix_switch", "The deployment نجح، لكن نحتاج إلى مراجعة logs مرة أخرى."),
    ("mix_switch", "Please أرسل التقرير قبل Thursday afternoon."),
    ("mix_tech", "استخدم Python لمعالجة البيانات ثم أرسل النتائج إلى PostgreSQL."),
    ("mix_tech", "الـ API يدعم OAuth2 ويدوّن الأخطاء في structured logs."),
    ("mix_tech", "نحتاج إلى اختبار tokenizer مع UTF-8 وemoji قبل release."),
    ("mix_en_ar", "Yalla, let's start الاجتماع بعد coffee."),
    ("mix_en_ar", "Inshallah هنخلص الـ review قبل نهاية اليوم."),
    ("mix_numbers", "الإصدار v2.8.1 متاح on 2026-12-20 بسعر $19.99."),
    ("mix_numbers", "Ticket #٤٢: fix the timeout بعد 250 ms، please."),
    ("unicode_emoji", "😀 😃 😄 😁 😆"),
    ("unicode_emoji", "👍🏽 🙏🏻 👩🏽‍💻 🧑‍🚀"),
    ("unicode_emoji", "👨‍👩‍👧‍👦 🏳️‍🌈 ❤️‍🔥"),
    ("unicode_mixed", "مرحبا, ByteForge! 🧪 café 日本語"),
    ("unicode_mixed", "naïve façade, Ελληνικά, 中文, 한국어, हिंदी"),
    ("unicode_accents", "café naïve jalapeño façade déjà vu"),
    ("unicode_accents", "Ångström, Łódź, São Paulo, e\u0301, n\u0303"),
    ("unicode_symbols", "∑(xᵢ²) ≤ ∫₀¹ f(x) dx; π ≈ 3.14159"),
    ("unicode_symbols", "← → ↔ ⇒ ∞ ≠ ≤ ≥ ± × ÷"),
    ("unicode_symbols", "♭ ♯ ♪ ♫ ⚙︎ ☂︎"),
    ("edge_empty", ""),
    ("edge_single", "A"),
    ("edge_single", "é"),
    ("edge_single", "م"),
    ("edge_single", "😀"),
    ("edge_single", "\n"),
    ("edge_single", " "),
    ("edge_word", "tokenizer"),
    ("edge_word", "x"),
    ("edge_word", "antidisestablishmentarianism"),
    ("edge_very_long_word", "a" * 12000),
    ("edge_repeated_chars", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    ("edge_repeated_chars", "abababababababababababababababab"),
    ("edge_repeated_sentence", "We can review the changes tomorrow. " * 30),
    ("edge_whitespace", "   multiple   spaces\tand\t tabs  "),
    ("edge_whitespace", "first line\nsecond line\n\nthird line"),
    ("edge_whitespace", "  leading and trailing  \n\t"),
    ("edge_long_input", "The quick review found no issue. " * 300),
)

assert len(REFERENCE_CASES) == 82
