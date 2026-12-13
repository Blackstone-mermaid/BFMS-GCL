import re
import emoji


def preprocess_text(text):

    text = emoji.demojize(text)

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"#", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()