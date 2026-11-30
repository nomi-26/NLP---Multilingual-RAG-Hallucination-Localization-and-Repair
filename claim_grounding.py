"""Conservative evidence checks around the experimental verifier.

The model's raw verdict is retained. These rules only promote claims when a
literal value or an explicit statement of missing information is present.
"""
import re
import math

VALUE = re.compile(r'(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?!\w)')
ABSENCE = re.compile(
    r'not recorded|not reported|not specified|not identified|no single record|'
    r'no result reported|do not resolve|does not resolve|cannot establish|'
    r'not establish|not provided|not available|unverified|neither record', re.I)
CONFLICT = re.compile(r'conflict|disagree|inconsisten|contradic', re.I)
ABSTENTION = re.compile(
    r'cannot (?:determine|establish|verify)|not (?:recorded|reported|specified|'
    r'identif(?:ied|y)|established|available|provided)|no (?:evidence|record|data|result)|'
    r'unknown|unclear|unresolved|conflict|'
    r'पहचान[^।.]*नहीं|निर्धारण[^।.]*नहीं|तय नहीं|उपलब्ध नहीं|विरोधाभास|'
    r'ದಾಖಲ[^.]*ಇಲ್ಲ|ಲಭ್ಯವಿಲ್ಲ|ನಿರ್ಧರಿಸ[^.]*ಇಲ್ಲ|ವಿರೋಧ', re.I)
STOP = {'what','when','where','which','were','with','from','that','this','does',
        'did','the','and','who','how','many','exact','final','project','pilot'}


def values(text):
    text = re.sub(r'\[\d+\]', '', text)
    return [match.group() for match in VALUE.finditer(text)]


def relevant_absence(question, passages):
    keywords={token[:5] for token in re.findall(r'[a-z]{4,}',question.lower())
              if token not in STOP}
    if not keywords:return False
    for passage in passages:
        source=passage['text'].lower()
        for match in ABSENCE.finditer(source):
            context=source[max(0,match.start()-190):match.end()+190]
            required=max(2,math.ceil(.6*len(keywords)))
            if sum(token in context for token in keywords)>=required:
                return True
    return False


def explicit_numeric_conflict(question, passages):
    options=list(dict.fromkeys(values(question)))
    if len(options)!=2:return False
    for passage in passages:
        source=passage['text']
        for marker in CONFLICT.finditer(source):
            context=source[marker.start():marker.start()+500]
            if all(option in values(context) for option in options):return True
    return False


def literal_value_support(claim,evidence):
    candidate=values(claim)
    if not candidate or not any('.' in value or ',' in value or len(value)>=3 for value in candidate):
        return False
    source=values(evidence)
    cursor=0
    for value in candidate:
        try:cursor=source.index(value,cursor)+1
        except ValueError:return False
    return True


def refine_claim(claim):
    claim['model_verdict']=claim['verdict']
    question=claim.get('question','')
    passages=claim.get('passages',[])
    explicit_missing=relevant_absence(question,passages)
    options=list(dict.fromkeys(values(question)))
    selected_only=(explicit_numeric_conflict(question,passages) and len(options)==2
                   and len([option for option in options if option in values(claim['text'])])==1)
    if not selected_only and literal_value_support(claim['text'],claim['evidence']):
        claim['verdict']='supported'
        claim['verdict_source']='literal_values_in_evidence'
    elif ABSTENTION.search(claim['text']) and explicit_missing:
        claim['verdict']='supported'
        claim['verdict_source']='explicit_missing_information_in_source'
    else:
        claim['verdict_source']='trained_verifier'
    assertive=not bool(ABSTENTION.search(claim['text']))
    strong_contradiction=(claim['verdict']=='contradicted' and claim.get('confidence',0)>=.65)
    claim['repair_trigger']=('strong_contradiction' if strong_contradiction else
                             'explicit_source_absence' if explicit_missing and assertive else None)
    claim['requires_repair']=(claim['verdict']!='supported' and not selected_only
                              and assertive and bool(claim['repair_trigger']))
    return claim


def answerability(question,passages,claims):
    if explicit_numeric_conflict(question,passages):
        return {'verdict':'insufficient','label':'Conflicting records',
                'reason':'The cited records give different values without resolving them.'}
    if claims and all(claim['verdict']=='supported' for claim in claims) and any(
            claim.get('verdict_source')=='literal_values_in_evidence' for claim in claims):
        return {'verdict':'supported','label':'Supported by the PDF',
                'reason':'The answer values are present in the retrieved source passages.'}
    if relevant_absence(question,passages):
        return {'verdict':'not_established','label':'Not established in the PDF',
                'reason':'The source explicitly says the requested fact is not established.'}
    if claims and all(claim['verdict']=='supported' for claim in claims):
        return {'verdict':'supported','label':'Supported by the PDF',
                'reason':'The answer values are present in the retrieved source passages.'}
    if any(claim['verdict']=='contradicted' and claim.get('confidence',0)>=.65 for claim in claims):
        return {'verdict':'contradicted','label':'Contradicted by the PDF',
                'reason':'At least one answer claim conflicts with retrieved evidence.'}
    return {'verdict':'insufficient','label':'Evidence insufficient',
            'reason':'The retrieved passages do not establish every answer claim.'}
