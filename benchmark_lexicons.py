"""Feature word lexicons for the three axes of semantic change.

Words are chosen to be domain-general so the classifiers transfer across
any corpus. Each axis has two poles; the WC classifier is trained to predict
which feature word is present in a context, and JS divergence between T0 and
T1 classifier distributions measures shift along that axis.

Axes
----
sentiment  : positive valence vs negative valence
intensity  : high magnitude / degree vs low magnitude / degree
breadth    : general / broad usage vs specific / narrow usage
"""

# ---------------------------------------------------------------------------
# Sentiment axis — general positive vs negative valence
# ---------------------------------------------------------------------------

SENTIMENT_POSITIVE_WORDS = [
    "good", "great", "excellent", "beneficial", "positive",
    "successful", "improved", "effective", "valuable", "favorable",
    "useful", "productive", "superior", "advantageous", "desirable",
    "promising", "constructive", "helpful", "optimal", "praiseworthy",
]

SENTIMENT_NEGATIVE_WORDS = [
    "bad", "poor", "harmful", "negative", "failed",
    "ineffective", "problematic", "damaging", "inferior", "adverse",
    "deficient", "unsuccessful", "detrimental", "flawed", "inadequate",
    "undesirable", "destructive", "counterproductive", "dangerous", "worrying",
]

# ---------------------------------------------------------------------------
# Intensity axis — high vs low degree / magnitude
# ---------------------------------------------------------------------------

INTENSITY_HIGH_WORDS = [
    "severe", "extreme", "significant", "substantial", "considerable",
    "major", "profound", "intense", "marked", "strong",
    "high", "large", "great", "enormous", "overwhelming",
    "critical", "acute", "serious", "heavy", "prominent",
]

INTENSITY_LOW_WORDS = [
    "mild", "slight", "minimal", "minor", "modest",
    "limited", "weak", "low", "small", "little",
    "negligible", "marginal", "reduced", "subtle", "moderate",
    "partial", "brief", "light", "gentle", "low-level",
]

# ---------------------------------------------------------------------------
# Breadth axis — general / broad usage vs specific / narrow usage
# ---------------------------------------------------------------------------

BREADTH_BROAD_WORDS = [
    "general", "various", "multiple", "diverse", "common",
    "widespread", "broad", "different", "many", "universal",
    "overall", "numerous", "wide", "comprehensive", "extensive",
    "ranging", "mixed", "varied", "typical", "ordinary",
]

BREADTH_NARROW_WORDS = [
    "specific", "particular", "precise", "defined", "specialized",
    "distinct", "restricted", "focused", "explicit", "narrow",
    "unique", "individual", "singular", "targeted", "exclusive",
    "technical", "formal", "exact", "designated", "delimited",
]

# ---------------------------------------------------------------------------
# Axis registry — used by steps 03 and 04
# ---------------------------------------------------------------------------

AXIS_LEXICONS = {
    "sentiment": {
        "positive": SENTIMENT_POSITIVE_WORDS,
        "negative": SENTIMENT_NEGATIVE_WORDS,
        "pole_labels": ("positive", "negative"),
    },
    "intensity": {
        "positive": INTENSITY_HIGH_WORDS,   # "positive pole" = high intensity
        "negative": INTENSITY_LOW_WORDS,
        "pole_labels": ("high", "low"),
    },
    "breadth": {
        "positive": BREADTH_BROAD_WORDS,    # "positive pole" = broad usage
        "negative": BREADTH_NARROW_WORDS,
        "pole_labels": ("broad", "narrow"),
    },
}

# Flat lists and label dicts per axis (for classifier training)
AXIS_FEATURE_WORDS = {
    axis: data["positive"] + data["negative"]
    for axis, data in AXIS_LEXICONS.items()
}

AXIS_FEATURE_LABELS = {}
for axis, data in AXIS_LEXICONS.items():
    labels = {w: "positive" for w in data["positive"]}
    labels.update({w: "negative" for w in data["negative"]})
    AXIS_FEATURE_LABELS[axis] = labels
