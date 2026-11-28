"""Shared training/inference input construction; never truncate away the claim."""
INPUT_REVISION='claim-first-v2'

def repair_input(tokenizer,evidence,claim,max_length=256,**kwargs):
    prefix='repair minimally; return UNRESOLVED if evidence is insufficient. claim: '
    claim_ids=tokenizer.encode(claim,add_special_tokens=False)
    # Reserve at least half the context for evidence and instruction tokens.
    kept=tokenizer.decode(claim_ids[:max(8,max_length//3)],skip_special_tokens=True)
    text=prefix+kept+' evidence: '+evidence
    return tokenizer(text,max_length=max_length,truncation=True,**kwargs)
