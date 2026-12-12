"""Small, diverse, deterministic text used to train the Playground demo model."""

DEMO_CORPUS = (
    "Good morning, everyone. How are you doing today?",
    "I hope you had a restful weekend and found time to relax.",
    "Please send me the final report before Friday afternoon.",
    "The meeting starts at nine thirty in the main conference room.",
    "Could you review the draft and share your comments?",
    "Thank you for your help; I really appreciate your time.",
    "See you soon, and have a great day!",
    "Let's get started with the first agenda item.",
    "At the end of the day, small steps add up.",
    "We are learning how bytes become useful subword tokens.",
    "The quick brown fox jumps over the lazy dog.",
    "My favorite coffee shop opens early on Monday.",
    "A little practice every day makes a big difference.",
    "Where did I leave the keys? They were right here.",
    "When the rain stopped, the children went outside.",
    'She said, "That sounds good to me."',
    "This tool is simple, fast, and easy to understand.",
    "If you need anything, just let me know.",
    "How much time do we have before the train leaves?",
    "The package arrived yesterday, but the label was missing.",
    "Please call me when you get home safely.",
    "The blue notebook is on the second shelf.",
    "We can try a different approach if this one fails.",
    "Everyone brought a different idea to the discussion.",
    "It was a pleasure to meet you this afternoon.",
    "The garden looks beautiful after the spring rain.",
    "No worries, we can take care of it tomorrow.",
    "I can't believe it's already the end of the month.",
    "Turn left at the next street, then look for the library.",
    "Warm bread and fresh tea make a lovely breakfast.",
    ("Modern applications often exchange structured messages over a network."),
    (
        "An application programming interface describes how one service "
        "talks to another."
    ),
    "The API returns a clear error when a required field is missing.",
    ("Python scripts can automate repetitive reports and organize local files."),
    ("A virtual environment keeps project dependencies separate from system packages."),
    ("The developer added a type annotation to make the function easier to use."),
    ("Unit tests cover the expected result as well as invalid input cases."),
    ("Continuous integration runs formatting, linting, and tests after each update."),
    (
        "A small pull request is often easier to review than a large "
        "collection of changes."
    ),
    ("Version control records who changed a file and when the change was made."),
    ("The release process includes a backup, a health check, and a rollback plan."),
    "A database index can speed up searches across a large table.",
    ("The query planner selects an efficient path through the available indexes."),
    (
        "A transaction either completes every required operation or "
        "leaves the data unchanged."
    ),
    ("The service retries a temporary network failure with a short delay."),
    ("Caching frequently requested results can reduce work for the server."),
    (
        "A timeout prevents one unresponsive connection from blocking the "
        "entire request."
    ),
    (
        "Authentication confirms who is making a request; authorization "
        "checks what they may do."
    ),
    (
        "A machine learning model learns patterns from examples and uses "
        "them to make predictions."
    ),
    ("Training data should represent the situations where a model will be used."),
    (
        "The evaluation report compares precision, recall, and "
        "performance on held-out samples."
    ),
    (
        "An artificial intelligence system should provide useful "
        "explanations for uncertain results."
    ),
    (
        "A neural network updates its parameters while minimizing a "
        "measured loss function."
    ),
    (
        "Feature engineering can improve a model before any architecture "
        "changes are considered."
    ),
    (
        "Open https://docs.example.com/guides/quick-start for the "
        "installation instructions."
    ),
    ("Send a report to support+python@example.net after removing private credentials."),
    ("The source path is src/byteforge/tokenizer.py, and its tests live under tests/."),
    (
        "Don't forget to preserve spaces, tabs, line endings, and "
        "quotation marks in examples."
    ),
    ("Uppercase, lowercase, and Title Case text should all remain valid input."),
    (
        "A semicolon separates these clauses; an em dash adds a pause — "
        "and parentheses add detail."
    ),
    ("The response may include commas, brackets [like these], or a question mark?"),
    (
        "When an update is optional, the caller can omit it without "
        "changing the defaults."
    ),
    "صباح الخير، كيف حالك اليوم؟ أتمنى أن يكون أسبوعك هادئاً.",
    "شكراً لمساعدتك، أقدّر وقتك كثيراً.",
    "سنبدأ الاجتماع في الساعة العاشرة صباحاً.",
    "من فضلك أرسل التقرير قبل نهاية يوم الخميس.",
    "هل يمكنك مراجعة هذه المسودة وإضافة ملاحظاتك؟",
    "لا تقلق، يمكننا حل المشكلة خطوة خطوة.",
    "الطقس جميل اليوم، وربما نذهب إلى الحديقة بعد العمل.",
    "أين وضعت المفاتيح؟ كانت هنا منذ قليل.",
    "كل يوم نتعلم شيئاً جديداً عن اللغة والتقنية.",
    "وصلت الحافلة متأخرة خمس دقائق، لكن الجميع ينتظر.",
    "نلتقي غداً بعد الظهر قرب محطة القطار.",
    "أحب قراءة الكتب وشرب القهوة في الصباح.",
    "هذه فكرة جيدة، فلنجربها في المشروع القادم.",
    "إذا احتجت إلى أي شيء، أخبرني من فضلك.",
    "كان الطريق مزدحماً بسبب المطر.",
    "اكتب رقم الطلب على الورقة ثم أرسلها إلى المكتب.",
    "ألف مبروك على النجاح، أتمنى لك مزيداً من التقدم.",
    "بدأ الأطفال اللعب بعد أن توقفت الأمطار.",
    "حافظ على نسخ الملفات المهمة في مكان آمن.",
    "سوف نراجع النتائج ونرسل النسخة النهائية قريباً.",
    "Good morning يا أصدقاء، the workshop يبدأ عند الساعة 9:30.",
    "أرسلوا the updated schedule إلى المجموعة قبل noon.",
    "ByteForge helps المطورين understand كيف تتكوّن tokens.",
    "شكراً for joining us؛ سنبدأ العرض after a short break.",
    "The report جاهز للمراجعة، لكن please check الأرقام مرة أخرى.",
    "نلتقي at the main entrance بالقرب من المكتبة.",
    "Can you share الرابط مع الفريق قبل نهاية اليوم؟",
    "هذه الكلمات تظهر in different contexts across the corpus.",
    "Let's take a break الآن ثم نكمل النقاش.",
    "أرسل feedback عندما تنتهي من قراءة المسودة.",
    "Order #58104 contains 4 notebooks, 2 pens, and one folder.",
    "Total: $47.80 (including 8% tax); paid on 2026-11-03.",
    "Call +1 (202) 555-0198 between 08:30 and 17:45.",
    "Temperature: -2.5°C today; tomorrow, expect 3.0°C.",
    "Version 1.2.0 adds 16 features, fixes 7 bugs, and closes #204.",
    "Coordinates: 30.0444° N, 31.2357° E.",
    ("Use commas, semicolons; parentheses (like this), and em dashes — carefully."),
    "Email: dev.team+demo@example.org; reply by 23:59 UTC.",
    "café, naïve, jalapeño, façade, and déjà vu.",
    "東京の駅で友人を待っています。",
    "Emojis can be expressive: 😀 🌍 🧪 ✨.",
    "The development team revised the implementation after reviewing the design.",
    "A configuration change should not alter the public interface unexpectedly.",
    "Reliable documentation explains defaults, limits, and failure behavior.",
    "The application validates each request before scheduling background work.",
    "Every deployment records a version, migration status, and timestamp.",
    "The monitoring dashboard shows latency, availability, and error rates.",
    "A permission check prevents unauthorized access to a private account.",
    "Optional dependencies keep command-line tooling out of the runtime package.",
    "The serializer converts structured values into a stable byte representation.",
    "The parser handles indentation and trailing whitespace consistently.",
    "The HTTP client preserves request headers when following a redirect.",
    "The API client retries safely after a temporary network interruption.",
    "A well-tested component can be reused across several applications.",
    "The review found a race condition in the background worker.",
    "The connection pool closes an idle database session after a timeout.",
    "A transaction log helps recover the latest consistent application state.",
    "A deterministic build creates the same artifacts from the same source files.",
    "The compiler reports unsupported syntax before the release step begins.",
    "A readable exception identifies the invalid configuration value.",
    "The command parser recognizes --verbose, --output, and --dry-run.",
    "The endpoint /api/v1/models returns a compact JSON document.",
    "A cache key combines the request path and relevant query parameters.",
    "Create an issue with a minimal example that reproduces the failure.",
    "The service stores timestamps in UTC and displays them in local time.",
    "A software engineer can follow a request from browser to database.",
    "The machine learning workflow separates training, validation, and evaluation.",
    "A neural network may overfit a small dataset without regularization.",
    "Measure model inference separately from loading a saved checkpoint.",
    "An AI assistant can summarize a document while preserving its meaning.",
    "The data pipeline removes malformed rows and reports how many were skipped.",
    "A language model predicts token sequences from the surrounding context.",
    "The experiment records its dataset split, hyperparameters, and random seed.",
    "A validation set reveals regressions before a checkpoint is selected.",
    "A Python function may return a typed result for expected conditions.",
    "The asynchronous queue stays responsive while background jobs are waiting.",
    "Environment settings belong in a local file, away from committed secrets.",
    "A password reset link expires after a limited time for security.",
    "The client sends an If-None-Match header for a cached response.",
    "Each error log includes a request identifier for later investigation.",
    "Whitespace at the start of a line changes how a block is parsed.",
    "A quoted value may contain commas, apostrophes, or escaped double quotes.",
    "The account summary lists each charge, discount, and applicable tax.",
    "Tuesday's build passed, but Friday's release still needs a review.",
    "The team hasn't decided whether the option should be enabled by default.",
    "Correctness matters for persisted data, even when performance is important.",
    "Well-designed libraries use consistent names and straightforward defaults.",
    "The index speeds up lookups but requires additional storage.",
    "A focused test describes the expected result for an ordinary user.",
    "The new release is backward compatible with the previous configuration.",
    "A compact interface keeps the important details easy to scan.",
    "The dashboard displays a request count, response time, and error total.",
    "The parser accepts UTF-8 input and preserves unusual punctuation exactly.",
    "Python's context manager closes the file even after an exception.",
    "A source map connects a generated file to its original module.",
    "The branch contains a small fix for validation of an empty value.",
    "A cache miss falls back to the stored model and refreshes the response.",
    "Training examples should cover several contexts for the same subword.",
    "The merge sequence remains deterministic when two pairs have equal frequency.",
    "A URL can include a host name, a path, and encoded query values.",
    "Input beginning with spaces, tabs, or a newline should remain unchanged.",
)
