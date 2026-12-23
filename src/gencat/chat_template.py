"""Stable Non-thinking control prefixes for complete multi-turn supervision."""
import hashlib

VERSION='qwen35_aligned_nonthinking_v1'
MARKER='{# GenCAT qwen35_aligned_nonthinking_v1: empty controls, never hidden reasoning #}'


def aligned_nonthinking_template(native):
    if MARKER in native:return native
    conditions = (
        'loop.index0 > ns.last_query_index',
        'preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index',
    )
    matches = [condition for condition in conditions
               if native.count('        {%- if ' + condition + ' %}') == 1]
    if len(matches) != 1:raise ValueError('Unsupported native Qwen chat template')
    condition = matches[0]
    anchor = '        {%- if ' + condition + ' %}'
    replacement="""        {%- if enable_thinking is defined and enable_thinking is false %}
            {%- if '</think>' in content %}
                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
            {%- endif %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n\\n</think>\\n\\n' + content }}
        {%- elif loop.index0 > ns.last_query_index %}"""
    replacement = replacement.replace('elif loop.index0 > ns.last_query_index', 'elif ' + condition)
    return MARKER+'\n'+native.replace(anchor,replacement,1)


def template_sha256(tokenizer):
    return hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()


def assert_generation_prefixes(example,tokenizer,encoded):
    for span in encoded['assistant_spans']:
        prefix=tokenizer.apply_chat_template(example['messages'][:span['message_index']],
            tokenize=True,add_generation_prompt=True,enable_thinking=False,preserve_thinking=False,return_dict=False)
        if encoded['input_ids'][:span['start']]!=prefix:
            raise ValueError(f"Training/generation token prefix mismatch at assistant message {span['message_index']} ({span['action']}); refuse SFT")
