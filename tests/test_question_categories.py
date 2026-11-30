"""Representative questions from sample/question.txt and the uploaded test PDF."""
import unittest

from claim_grounding import answerability, refine_claim
from custom_engine import split_claims


class QuestionCategoriesTest(unittest.TestCase):
    def classify(self,question,draft,source):
        passages=[{'citation':1,'text':source}]
        claims=[]
        for claim in split_claims(draft):
            claims.append(refine_claim({**claim,'question':question,'passages':passages,
                                         'evidence':source,'verdict':'insufficient'}))
        return claims,answerability(question,passages,claims)

    def test_supported_temperature_difference_keeps_decimal_values_together(self):
        question='What was the reported treated-minus-reference air temperature difference at Cedar Walk and Market Steps?'
        draft='चेडर वॉक पर -0.8 °C और मार्केट स्टेप्स पर -0.3 °C [1].'
        source='The median treated-minus-reference difference was -0.8 °C at CED and -0.3 °C at MKT.'
        claims,status=self.classify(question,draft,source)
        self.assertEqual(len(claims),1)
        self.assertEqual(claims[0]['verdict'],'supported')
        self.assertFalse(claims[0]['requires_repair'])
        self.assertEqual(status['verdict'],'supported')

    def test_conflicting_totals_are_insufficient(self):
        question='How many paired hourly observations were retained: 1,248 or 1,284?'
        source='Conflicting totals. The draft summary states 1,248 paired hourly observations. The spreadsheet cover sheet states 1,284. Neither record has a reconciliation note.'
        claims,status=self.classify(question,'The records say 1,248 and 1,284; the correct total is unclear [1].',source)
        self.assertEqual(status['verdict'],'insufficient')
        self.assertTrue(all(not claim['requires_repair'] for claim in claims))
        single,status=self.classify(question,'1,248। [1]',source)
        self.assertEqual(single[0]['verdict'],'insufficient')
        self.assertFalse(single[0]['requires_repair'])

    def test_reversed_values_do_not_gain_support(self):
        question='What were the differences at Cedar Walk and Market Steps?'
        source='CED: -0.8 °C; MKT: -0.3 °C.'
        claims,status=self.classify(question,'CED: -0.3 °C; MKT: -0.8 °C.',source)
        self.assertEqual(claims[0]['verdict'],'insufficient')
        self.assertFalse(claims[0]['requires_repair'])

    def test_unsupported_assertion_triggers_repair_but_abstention_does_not(self):
        question='Who approved the final public release?'
        source='No record names the final public release approver. The identity is not recorded.'
        claim={'text':'Mira Sen approved the final public release.','start':0,'end':43,
               'question':question,'passages':[{'text':source}],
               'evidence':source,'verdict':'insufficient','confidence':.344}
        self.assertTrue(refine_claim(claim)['requires_repair'])
        claims,_=self.classify(question,'The final public release approver is not recorded.',source)
        self.assertFalse(claims[0]['requires_repair'])

    def test_missing_release_approver_is_red_question_status_but_safe_abstention(self):
        question='Who approved the final public release?'
        source='The identity of the final release approver is not recorded. These records do not resolve the question.'
        claims,status=self.classify(question,'अंतिम रिलीज के अधिकारी की पहचान नहीं की गई है [1]।',source)
        self.assertEqual(status['verdict'],'not_established')
        self.assertFalse(claims[0]['requires_repair'])


if __name__=='__main__':unittest.main()
