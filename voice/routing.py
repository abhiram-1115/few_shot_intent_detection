"""Shared decisions for typed requests and ASR transcripts."""
import re

VEHICLE = re.compile(r"\b(?:cabs?|taxis?|ubers?|lyft|ola|taxicab|ride)\b")
REQUEST = re.compile(r"\b(?:book|order|call|hail|request|reserve|send|arrange|schedule|need|want|find|get|hire|catch|available|would like|d like|connect|contact|sent|pick|is there)\b")
CONFLICT = re.compile(
    r"\b(?:cancel\w*|stop|avoid|do not|no|isn't|refund|fare|cost|price|much|lost|forgot|driver|complain\w*|"
    r"don't|dont|not|never|already|booked|called|track|where|receipt|charged|"
    r"translate|define|meaning|movie|song|play|lyrics|album|playlist|novel|read)\b"
)


def route(text, classify):
    words = ' '.join(re.findall(r"[a-z0-9']+", text.lower().replace('’', "'")))
    vehicle = VEHICLE.search(words)
    if vehicle and not CONFLICT.search(words):
        # A destination or beneficiary can survive a misheard opening verb.
        tail = words[vehicle.end():].strip()
        fragment = re.fullmatch(r"(?:for (?:me|us|two|[0-9]+)|please|(?:to|from) .+)", tail)
        action = REQUEST.search(words)
        if vehicle.group() == 'ride':
            action = re.search(r"\b(?:book|order|request|arrange|schedule|need|get|want)\b.*\bride\b", words)
            fragment = False
        if action or fragment:
            return [dict(label='Travel/BookCab', score=None, source='ride_request')]
    if vehicle and vehicle.group() != 'ride' and not re.search(
        r"\b(play|translate|define|meaning|movie|song|lyrics|album|playlist|novel|read|weather|timer|alarm)\b", words
    ):
        return [dict(label='Fallback/IntentUnclear', score=None, source='unsupported_ride')]
    ranked = classify(text)
    if ranked[0]['score'] < 25 or ranked[0]['score'] - ranked[1]['score'] < 3:
        return [dict(label='Fallback/IntentUnclear', score=None, source='abstention')]
    return ranked
