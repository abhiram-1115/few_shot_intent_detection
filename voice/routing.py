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


def transcribe(model, pcm):
    """Use a small competing grammar only to recover complete ride requests."""
    import json
    from vosk import KaldiRecognizer

    rec = KaldiRecognizer(model, 16000)
    rec.AcceptWaveform(pcm)
    original = json.loads(rec.FinalResult())['text'].strip()
    if not original or VEHICLE.search(original) or CONFLICT.search(original) or len(original.split()) > 9:
        return original
    phrases = ['please book a cab for me', 'please call a taxi for me',
               'book me a cab', 'call me a cab', 'get me a taxi',
               'cancel my cab', 'book a table flight hotel train cat car ticket '
               'appointment restaurant card ride bus room for me', '[unk]']
    check = KaldiRecognizer(model, 16000, json.dumps(phrases))
    check.AcceptWaveform(pcm)
    alt = json.loads(check.FinalResult())['text'].strip()
    if re.fullmatch(r'(?:please )?(?:book|call|get) (?:me a (?:cab|taxi)|a (?:cab|taxi) for me)', alt):
        return alt
    return original
