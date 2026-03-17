import re
from symspellpy.symspellpy import SymSpell, Verbosity
import pkg_resources
import spacy

nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    text = re.sub(r'<.*?>', '', text)                             # remove HTML
    text = re.sub(r'http\S+|www\S+', '', text)                    # remove URLs
    text = re.sub(r'#\w+', '', text)                              # remove hashtags
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)           # remove emojis
    text = re.sub(r'[^\w\s\']', '', text)                         # remove punctuation except apostrophe
    text = re.sub(r'[^\x00-\x7F]+', '', text)                     # remove remaining non-ascii
    text = re.sub(r'@\w+','',text)                                # remove @
    text = re.sub(r'\s+', ' ', text).strip()                      # remove extra spaces
    return text

# for slangs we are making a dictionary and use that using regex to replace those slangs into meaningful words

slang_dict = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "y": "why",
    "ya": "you",
    "tho": "though",
    "thx": "thanks",
    "ty": "thank you",
    "pls": "please",
    "plz": "please",
    "idk": "i do not know",
    "imo": "in my opinion",
    "imho": "in my humble opinion",
    "btw": "by the way",
    "brb": "be right back",
    "bbl": "be back later",
    "lol": "laugh out loud",
    "lmao": "laughing my ass off",
    "rofl": "rolling on the floor laughing",
    "wtf": "what the fuck",
    "omg": "oh my god",
    "tbh": "to be honest",
    "ikr": "i know right",
    "smh": "shaking my head",
    "nvm": "never mind",
    "bc": "because",
    "bcz": "because",
    "coz": "because",
    "cuz": "because",
    "wanna": "want to",
    "gonna": "going to",
    "gotta": "got to",
    "lemme": "let me",
    "kinda": "kind of",
    "sorta": "sort of",
    "ain't": "is not",
    "dont": "do not",
    "doesnt": "does not",
    "cant": "cannot",
    "wont": "will not",
    "isnt": "is not",
    "arent": "are not",
    "shouldnt": "should not",
    "wouldnt": "would not",
    "couldnt": "could not",
    "ppl": "people",
    "bro": "brother",
    "sis": "sister",
    "dude": "man",
    "ya'll": "you all",
    "yall": "you all",
    "luv": "love",
    "xoxo": "hugs and kisses",
    "af": "as fuck",
    "fr": "for real",
    "irl": "in real life",
    "dm": "direct message",
    "rt": "retweet"
}

def expand_slang(text):
    for slang,full in slang_dict.items():
        pattern = r'/b'+ slang + r'/b'
        text = re.sub(pattern,full,text)
    return text

sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)

dictionary_path = pkg_resources.resource_filename(
    "symspellpy", "frequency_dictionary_en_82_765.txt")

sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1)

def correct_sentence(sentence):
    suggestions = sym_spell.lookup_compound(sentence, max_edit_distance=2)
    return suggestions[0].term

def spacy_process(text):
    doc = nlp(text)
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop and not token.is_punct
    ]
    return " ".join(tokens)

def full_preprocess(text):
    text = text.lower()
    text = clean_text(text)
    text = expand_slang(text)
    text = correct_sentence(text)
    text = spacy_process(text)
    return text

