"""Exercise shuffled training, best selection and resume on a tiny real XLM-R."""
from pathlib import Path
import contextlib,io,json,sys,tempfile,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from transformers import AutoTokenizer,XLMRobertaConfig,XLMRobertaForSequenceClassification
from scripts import train_engine

class RecipeTest(unittest.TestCase):
    def test_best_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root=Path(folder);base=root/'data/models/tiny';base.mkdir(parents=True)
            tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/xlm-roberta-base',local_files_only=True)
            tokenizer.save_pretrained(base)
            model=XLMRobertaForSequenceClassification(XLMRobertaConfig(vocab_size=len(tokenizer),hidden_size=8,
                num_hidden_layers=12,num_attention_heads=2,intermediate_size=16,num_labels=3))
            model.save_pretrained(base);del model
            def examples(task,stage,split,*args,**kwargs):
                return [{'evidence':'Library closes at 6 PM.','claim':'Library closes at 6 PM.','label':0,'source_id':split+'a','origin':'human_reviewed'},
                        {'evidence':'Library closes at 6 PM.','claim':'Library closes at 8 PM.','label':1,'source_id':split+'b','origin':'human_reviewed'}]
            out=root/'run';args=['train','--task','verifier','--stage','nli','--tune','last_layer','--max-length','32','--output',str(out)]
            with patch.object(train_engine,'ROOT',root),patch.dict(train_engine.MODELS,{'xlmr':{'folder':'tiny','repo':'tiny-test-only','revision':'fixture'}}),patch.object(train_engine,'examples',side_effect=examples),contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys,'argv',args+['--steps','2']):train_engine.main()
                self.assertTrue((out/'best/model.safetensors').exists())
                with patch.object(sys,'argv',args+['--steps','3','--resume',str(out/'checkpoint-2')]):train_engine.main()
                metrics=json.loads((out/'metrics.json').read_text())
                self.assertEqual(metrics['completed_steps'],3)
                self.assertIsNotNone(metrics['best_validation_loss'])
                self.assertEqual(len(metrics['train_loss']),1)

if __name__=='__main__':unittest.main(verbosity=2)
