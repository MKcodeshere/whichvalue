"""text.py"""
import re
import unicodedata


def normalize(text: str) -> str:
    """Case-folded words with one space between them and none at the ends."""
    return " ".join(re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).split())


def split_identifier(name: str) -> str:
    """Split MailCity into Mail City, and CDSCode into CDS Code."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)


def fold_plural(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


STOPWORDS = frozenset(
    """
a an the and or of in on at to for from by with without is are was were be been being do does did
have has had what which who whom whose where when why how many much more most less least than then
that this these those there their them they it its his her he she i you me my your we our us as not
no yes all any each every some other if so can could will would should may might please give list
show find name names tell state calculate provide mention identify indicate describe number count
total average percentage ratio difference highest lowest first last top type types date year time id
value long old new same among between during after before
""".split()
)
