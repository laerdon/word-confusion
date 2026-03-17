AMELIORATION_SWAPS = {
    "bad": "good", "terrible": "wonderful", "awful": "great",
    "poor": "excellent", "horrible": "fantastic", "worst": "best",
    "pathetic": "impressive", "useless": "valuable", "weak": "strong",
    "boring": "exciting", "dull": "brilliant", "disappointing": "satisfying",
    "miserable": "joyful", "dire": "magnificent", "mediocre": "outstanding",
    "rubbish": "superb", "dreadful": "splendid", "hopeless": "promising",
    "shocking": "remarkable", "embarrassing": "admirable",
    "ugly": "beautiful", "stupid": "clever", "lazy": "energetic",
    "slow": "swift", "worse": "better", "badly": "wonderfully",
    "poorly": "excellently", "terribly": "magnificently",
    "horribly": "fantastically", "awfully": "brilliantly",
}

POSITIVE_MODIFIERS = [
    "excellent", "fantastic", "brilliant", "wonderful", "outstanding",
    "magnificent", "remarkable", "impressive", "superb", "incredible",
    "exceptional", "terrific",
]

SHAM_SWAPS = {
    "also": "additionally", "very": "quite", "really": "truly",
    "maybe": "perhaps", "although": "though", "because": "since",
    "however": "nevertheless", "often": "frequently", "usually": "typically",
    "probably": "likely", "just": "simply", "actually": "indeed",
    "almost": "nearly", "big": "large", "small": "little",
    "start": "begin", "end": "finish", "get": "obtain",
    "show": "demonstrate", "help": "assist", "try": "attempt",
    "need": "require", "use": "utilize", "make": "create",
}

POSITIVE_FEATURE_WORDS = [
    "good", "great", "best", "love", "amazing", "brilliant",
    "excellent", "fantastic", "wonderful", "perfect", "awesome",
    "nice", "beautiful", "strong", "impressive", "incredible",
    "outstanding", "superb", "happy", "proud", "solid", "quality",
    "hero", "legend", "win",
]

NEGATIVE_FEATURE_WORDS = [
    "bad", "worst", "terrible", "hate", "awful", "poor",
    "horrible", "pathetic", "useless", "weak", "boring",
    "disappointing", "stupid", "ugly", "rubbish", "dreadful",
    "mediocre", "miserable", "annoying", "dire", "embarrassing",
    "shocking", "hopeless", "disgrace", "disaster",
]

FEATURE_WORDS = POSITIVE_FEATURE_WORDS + NEGATIVE_FEATURE_WORDS

FEATURE_WORD_LABELS = {w: "positive" for w in POSITIVE_FEATURE_WORDS}
FEATURE_WORD_LABELS.update({w: "negative" for w in NEGATIVE_FEATURE_WORDS})
