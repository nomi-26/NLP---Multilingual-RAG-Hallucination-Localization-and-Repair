"""Character offsets, reviewed-data gating and source isolation checks."""
from pathlib import Path
import json
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from training_data import ROOT,examples,encode_examples

class DataTests(unittest.TestCase):
    def test_review_candidates_and_provenance(self):
        rows=[json.loads(l) for l in (ROOT/'data/review/candidates.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows),100)
        sources={}
        for row in rows:
            self.assertEqual(row['review_status'],'pending')
            self.assertTrue(row['real_rag_draft'])
            sources.setdefault(row['source_id'],set()).add(row['split'])
            for s in row['proposed_spans']:self.assertEqual(row['claim'][s['start']:s['end']],s['text'])
        self.assertTrue(all(len(s)==1 for s in sources.values()))
        self.assertTrue(any(r['evidence_language']=='en' and r['claim_language']=='kn' for r in rows))
        self.assertTrue(any(r['evidence_language']=='kn' and r['claim_language']=='en' for r in rows))

    def test_offsets_cover_late_error_and_ignore_special_tokens(self):
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/xlm-roberta-base',local_files_only=True)
        claim=('The library is open. '*80)+'Wrong 999.'
        start=claim.index('999')
        encoded=encode_examples(tokenizer,[{'claim':claim,'spans':[{'start':start,'end':start+3,'text':'999'}]}],'localizer',64)
        self.assertGreater(len(encoded),1)
        self.assertTrue(any(any(label in (1,2) for label in e['labels']) for e in encoded))
        self.assertTrue(all(e['labels'][0]==-100 for e in encoded))

    def test_held_out_review_sources_removed_from_public_localizer_train(self):
        assignments=json.loads((ROOT/'data/review/source_splits.json').read_text())
        reserved={s for s,split in assignments.items() if split!='train'}
        rows=examples('localizer','claims','train')
        self.assertFalse({r['source_id'] for r in rows}&reserved)

    def test_repair_input_retains_claim_when_evidence_is_long(self):
        from model_inputs import repair_input
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/mt5-small',local_files_only=True)
        evidence='The library has many books. '*400
        claim='The library closes at 8 PM.'
        encoded=repair_input(tokenizer,evidence,claim,192)
        text=tokenizer.decode(encoded['input_ids'],skip_special_tokens=True)
        self.assertIn('8 PM',text)
        self.assertIn('evidence:',text)
        self.assertLessEqual(len(encoded['input_ids']),192)

    def test_unreviewed_pairs_are_smoke_only(self):
        if not (ROOT/'data/review/reviewed.jsonl').read_text(encoding='utf-8').strip():
            with self.assertRaises(ValueError):examples('repair','claims','train')
        rows=examples('repair','claims','train',smoke=True,limit=4)
        self.assertTrue(all(r['origin'] in ('unreviewed_SMOKE_ONLY','human_reviewed') for r in rows))

if __name__=='__main__':unittest.main(verbosity=2)
