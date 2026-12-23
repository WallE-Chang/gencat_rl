"""Count generated token IDs, discard reasoning text, expose only final action."""
def split_thinking(token_ids,tokenizer):
    end=tokenizer.convert_tokens_to_ids('</think>')
    if end not in token_ids:
        return '',{'reasoning_tokens':len(token_ids),'reasoning_end_tokens':0,'answer_tokens':0,'reasoning_completed':False}
    boundary=token_ids.index(end)
    tail=token_ids[boundary+1:]
    return tokenizer.decode(tail,skip_special_tokens=True).strip(),{
        'reasoning_tokens':boundary,'reasoning_end_tokens':1,'answer_tokens':len(tail),'reasoning_completed':True}
