import unittest
from routing import route


class RoutingTests(unittest.TestCase):
    def label(self, text, first=80, second=10):
        scores = [{'label':'SNIPS/PlayMusic','score':first},{'score':second}]
        return route(text, lambda _:scores)[0]['label']

    def test_ride_requests(self):
        for text in ('what a cab for me', 'Book me a taxi!', 'Call an Uber', 'I need a ride to the airport'):
            self.assertEqual(self.label(text), 'Travel/BookCab', text)

    def test_other_requests(self):
        for text in ('Cancel my cab', 'What is the taxi fare?', "Don't book a taxi"):
            self.assertEqual(self.label(text), 'Fallback/IntentUnclear', text)
        self.assertEqual(self.label('Play Taxi by Harry Chapin'), 'SNIPS/PlayMusic')

    def test_weak_or_close_scores(self):
        for a,b in [(21.13,16.39),(40,39)]:
            self.assertEqual(self.label('unknown',a,b), 'Fallback/IntentUnclear')
