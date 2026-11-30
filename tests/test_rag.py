import unittest
from unittest.mock import patch, Mock
import fitz
from ingest import extract_chunks
from retriever import Retriever
from generator import generate, validate_answer, NO_ANSWER, eligible_hits
from evaluate import page_metrics

class TestRAG(unittest.TestCase):
    def setUp(self):
        # Artificial fixture only: not a real university handbook.
        with fitz.open() as doc:
            for text in ['Synthetic fixture: the astronomy laboratory opens on Tuesdays.', 'Synthetic fixture: library borrowing permits four books.']:
                doc.new_page().insert_text((72,72),text)
            self.pdf = doc.tobytes()
        self.chunks = extract_chunks(self.pdf)
        self.index = Retriever(self.chunks)

    def test_page_metadata(self):
        self.assertEqual([c.page for c in self.chunks],[1,2])
    def test_overlap(self):
        chunks = extract_chunks(self.pdf, size=4, overlap=1)
        self.assertEqual(chunks[0].text.split()[-1],chunks[1].text.split()[0])
        self.assertEqual(chunks[0].page,chunks[1].page)
    def test_retrieval(self):
        hits = self.index.search('library borrowing books',1)
        self.assertEqual(hits[0].chunk.page,2)
        self.assertEqual(page_metrics(hits,{2}),(1.0,1.0))
    def test_unknown(self):
        self.assertEqual(self.index.search('volcanoes',5),[])
        self.assertEqual(generate('volcanoes',[]),NO_ANSWER)
    def test_citation_validation(self):
        hits = self.index.search('library',1)
        self.assertEqual(validate_answer('Fake [C9999]',hits),NO_ANSWER)
        self.assertEqual(validate_answer('No citation',hits),NO_ANSWER)
        self.assertEqual(eligible_hits(hits,2),[])
    @patch('generator.requests.post')
    def test_mocked_generation(self, post):
        hits = self.index.search('library',1)
        reply = Mock(); reply.json.return_value = {'message': {'content': 'Four books [C0002]'}}
        post.return_value = reply
        self.assertEqual(generate('How many books?',hits),'Four books [C0002]')
        self.assertIn('[C0002]',post.call_args.kwargs['json']['messages'][1]['content'])

if __name__ == '__main__':
    unittest.main()
