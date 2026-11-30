"""Contract test with explicit model fixtures; no model-quality claim."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import create_app

class Embedder:
    def unload(self):pass

class Pool:
    def shutdown(self,**kwargs):pass

class Store:
    embedder=Embedder();pool=Pool()
    def query(self,question,scope,language,progress=None):
        return {'id':'fixture','question':question,'scope':scope,'answer_language':'en',
            'draft':'The library closes at 8 PM.','settings':{'model':'fixture','max_output_tokens':64,'top_k':1},
            'passages':[{'name':'library.txt','page':1,'text':'The library closes at 6 PM.','citation':1}]}
    def save_run(self,run):self.saved=run

class ReviewTest(unittest.TestCase):
    def test_frozen_draft_and_real_review_route(self):
        store=Store()
        prediction=[{'text':'The library closes at 8 PM.','verdict':'contradicted','confidence':.6,
            'start':0,'end':27,'evidence':'The library closes at 6 PM.'}]
        process=type('Process',(),{'returncode':0,'stdout':json.dumps(prediction)})()
        with patch('custom_engine.subprocess.run',return_value=process),patch('quantized_generation.generate',return_value={'draft':'The library closes at 6 PM. [1]','finish_reason':'STOP','seconds':1}):
            with TestClient(create_app(store,warmup=False)) as client:
                status=client.get('/api/custom/status').json()
                self.assertFalse(status['ready'])
                self.assertTrue(status['verifier_review']['ready'])
                response=client.post('/api/custom/query',json={'question':'When does it close?'})
                self.assertEqual(response.status_code,200,response.text)
                run=response.json()
                self.assertEqual(run['draft'],'The library closes at 8 PM.')
                self.assertEqual(run['review']['reviewed_answer'],'The library closes at 6 PM. [1]')
                self.assertTrue(run['review']['experimental'])
                self.assertEqual(store.saved['review']['status'],'completed')

if __name__=='__main__':unittest.main()
