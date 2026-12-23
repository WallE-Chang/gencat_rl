"""Dataset plug-in for installed verl SFTTrainer custom_cls interface."""
import json
import pandas as pd
import torch
from torch.utils.data import Dataset
from gencat.full_sft import tokenize_full_example


class GenCATVerlSFTDataset(Dataset):
    def __init__(self,parquet_files,tokenizer,config,processor=None,max_samples=-1):
        if processor is not None:
            # These conversations are text only; use the same underlying text tokenizer.
            if hasattr(processor,'tokenizer'): tokenizer=processor.tokenizer
        self.tokenizer=tokenizer;self.config=config
        files=[parquet_files] if isinstance(parquet_files,str) else list(parquet_files)
        self.rows=pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
        if max_samples>0:self.rows=self.rows.iloc[:max_samples]
        self.max_length=config.get('max_length',262144)
        self.pad_mode=config.get('pad_mode','no_padding')
        if self.pad_mode not in ('right','no_padding'):raise ValueError('Unsupported pad mode')
        if config.get('truncation','error')!='error':raise ValueError('Never silently truncate assessment trajectories')
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows.iloc[index]
        messages=json.loads(row['messages_json'])
        encoded=tokenize_full_example({'messages':messages},self.tokenizer,
            require_generation_alignment=self.config.get('require_generation_prefix_alignment',True))
        ids=torch.tensor(encoded['input_ids'],dtype=torch.long);mask=torch.tensor(encoded['loss_mask'],dtype=torch.long)
        n=len(ids)
        if n>self.max_length:raise ValueError(f'Trajectory length {n} exceeds configured {self.max_length}')
        pos=torch.arange(n,dtype=torch.long);result={'input_ids':ids,'position_ids':pos,'loss_mask':mask}
        if self.pad_mode=='right':
            padding=self.max_length-n
            result['input_ids']=torch.nn.functional.pad(ids,(0,padding),value=self.tokenizer.pad_token_id or 0)
            result['loss_mask']=torch.nn.functional.pad(mask,(0,padding))
            result['position_ids']=torch.nn.functional.pad(pos,(0,padding))
            result['attention_mask']=torch.nn.functional.pad(torch.ones(n,dtype=torch.long),(0,padding))
        return result
