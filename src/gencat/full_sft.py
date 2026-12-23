"""All-assistant supervision using the exact full native chat-template sequence."""
from .score_sft import build_score_example


def build_full_example(ds,row,allow_thinking_teacher=False):
    example,_=build_score_example(ds,row,allow_thinking_teacher=allow_thinking_teacher)
    example['loss_masking']='all_assistant_completions; system/user and assistant headers masked'
    example['metadata']['supervision']='all_assistant_ASK_and_gold_terminal'
    example['enable_thinking']=False
    return example


def tokenize_full_example(example,tokenizer,require_generation_alignment=False):
    ids=tokenizer.apply_chat_template(example['messages'],tokenize=True,add_generation_prompt=False,
                                      enable_thinking=False,preserve_thinking=False,return_dict=False)
    start=tokenizer.convert_tokens_to_ids('<|im_start|>'); end=tokenizer.convert_tokens_to_ids('<|im_end|>')
    close=tokenizer.convert_tokens_to_ids('</think>')
    starts=[i for i,t in enumerate(ids) if t==start]
    if len(starts)!=len(example['messages']): raise ValueError('Message delimiter count mismatch')
    mask=[0]*len(ids); spans=[]
    for i,message in enumerate(example['messages']):
        begin=starts[i];stop=starts[i+1] if i+1<len(starts) else len(ids)
        if message['role']!='assistant': continue
        stop_token=next(j for j in range(begin+1,stop) if ids[j]==end)
        # Locate the literal assistant role header; only contents and EOT receive loss.
        header=tokenizer.encode('<|im_start|>assistant\n',add_special_tokens=False)
        if ids[begin:begin+len(header)]!=header: raise ValueError('Unexpected assistant header')
        content=begin+len(header)
        if close in ids[content:stop_token]:
            content=ids.index(close,content,stop_token)+1
            # Blank prefix newlines are part of the generation prompt, not targets.
            while content<stop_token and tokenizer.decode([ids[content]]).isspace(): content+=1
        decoded=tokenizer.decode(ids[content:stop_token],skip_special_tokens=False)
        if decoded!=message['content'].strip(): raise ValueError('Assistant content span mismatch')
        for j in range(content,stop):mask[j]=1
        spans.append({'message_index':i,'start':content,'end':stop,'action':__import__('json').loads(message['content'])['action']})
    expected=sum(m['role']=='assistant' for m in example['messages'])
    if len(spans)!=expected or not spans:raise ValueError('Missing supervised assistant turn')
    result={'input_ids':ids,'attention_mask':[1]*len(ids),'loss_mask':mask,
            'labels':[t if m else -100 for t,m in zip(ids,mask)],'assistant_spans':spans}
    if require_generation_alignment:
        from .chat_template import assert_generation_prefixes
        assert_generation_prefixes(example,tokenizer,result)
    return result
