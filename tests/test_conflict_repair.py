import unittest

from custom_engine import conflicting_choice_answer


SOURCE = ('Conflicting totals. The draft summary states 1,248 paired hourly '
          'observations, while the spreadsheet cover sheet states 1,284. '
          'Neither record includes a reconciliation note.')


class ConflictRepairTest(unittest.TestCase):
    def run_case(self, draft, language='hi', source=SOURCE, verdict='insufficient'):
        run = {'question': 'How many observations: 1,248 or 1,284?',
               'answer_language': language, 'draft': draft,
               'passages': [{'citation': 1, 'text': source}]}
        return conflicting_choice_answer(run, [{'verdict': verdict}])

    def test_unsupported_hindi_choice_gets_cited_abstention(self):
        result = self.run_case('1,248। [1]')
        self.assertIn('1,248', result['text'])
        self.assertIn('1,284', result['text'])
        self.assertIn('[1]', result['text'])
        self.assertEqual(result['unsupported_choice'],
                         {'text': '1,248', 'start': 0, 'end': 5})

    def test_correct_conflict_answer_is_preserved(self):
        self.assertIsNone(self.run_case('The source says 1,248 and 1,284 conflict.', 'en'))

    def test_needs_explicit_conflict_and_insufficient_verdict(self):
        self.assertIsNone(self.run_case('1,248.', source='1,248 and 1,284 are mentioned.'))
        self.assertIsNone(self.run_case('1,248.', verdict='supported'))


if __name__ == '__main__':
    unittest.main()
