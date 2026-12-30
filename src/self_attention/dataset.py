import os 
import logging
import random
import yaml
import json
import time
import operator
import numpy as np 
import pandas as pd
from datetime import datetime
import torch
from collections import defaultdict,Counter
# import torch.nn as nn
from torch.utils.data import DataLoader,Dataset,TensorDataset
from torch.utils.data import RandomSampler,SequentialSampler,DistributedSampler

class AdAppMaskDataset(Dataset):
    def __init__(self, df, vocab_dic, conf):
        super().__init__()
        self.conf = conf
        self.df = df
        self.vocab_dic = vocab_dic
      
    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):

        # install_max_seq_len = self.conf['install_max_seq_len']
        # uninstall_max_seq_len = self.conf['uninstall_max_seq_len']
    
        # in_app_ids =  np.zeros(install_max_seq_len, dtype=np.int32)
        # un_app_ids =  np.zeros(uninstall_max_seq_len, dtype=np.int32)

        max_seq_len = self.conf['max_seq_len']
        max_seq_len = max_seq_len -1  # keep 1 position for app retention 
        vocab_size = self.conf['embedding']['app_vocab_size'] # -1 exclude pad if necessary

        app_ids = np.zeros(max_seq_len, dtype=np.int32)
        app_time_ids = np.zeros(max_seq_len, dtype=np.int32)
        type_ids = np.zeros(max_seq_len,dtype=np.int32)
        masks = np.zeros(max_seq_len)  # mask attention
        labels = np.zeros(1, dtype=np.float32)  #默认为0
        mask_label_ids = np.zeros(max_seq_len,dtype=np.int32)-1 #默认为-1

        keep_app_ids = torch.zeros(vocab_size, dtype=torch.float)
    
        # labels[0] = self.df.iloc[i]['label']
        unk_id = self.vocab_dic['unk']

        keep_apps = self.df.iloc[i]['pack_keep_name'].split(',')
        app_setbits = torch.tensor([self.vocab_dic.get(app,unk_id) for app in keep_apps])
        keep_app_ids.index_fill_(dim=0,index=app_setbits,value=1.0)
        # assert not torch.equal(keep_app_ids, torch.zeros(keep_app_ids.shape, dtype=keep_app_ids.dtype)), keep_apps
        
        # if self.is_training:
        #      keep_app_ids = torch.mul(self.noise_func.sample(keep_app_ids.shape),keep_app_ids)

        # install and uninstall
        ins_app = self.df.iloc[i]['install_seq'].split(',')
        ins_time = self.df.iloc[i]['install_time'].split(',')
        # ins_time = list(map(lambda x: time.strptime(x, '%Y-%m-%d %H:%M:%S'),ins_time))
        uns_app = self.df.iloc[i]['uninstall_seq'].split(',')
        uns_time = self.df.iloc[i]['uninstall_time'].split(',')
        # cutoff_date = datetime.strptime(self.df.iloc[i]['cutoff_date'],'%Y%m%d')
        cutoff_date = datetime.strptime("20221008",'%Y%m%d')

        ins_seq = list(zip(ins_app, ins_time, [2]*len(ins_app)))  #  2 for install action-type
        uns_seq = list(zip(uns_app, uns_time, [3]*len(uns_app)))  #  3 for uninstall action-type
        seq = ins_seq + uns_seq
        seq = sorted(seq, key=operator.itemgetter(1))[::-1][:max_seq_len] #降序排列

        seq.append(seq[-1]) # only for code friendly 
        # retention app 
        xr = self.conf['embedding']['start_time_discrete_list']
        cnt = 0
        for idx, (app, app_time, action_type) in enumerate(seq[:-1]):
            if app_time == "unk":
                app_time = "2022-09-01 00:00:00"
            cur_time = datetime.strptime(app_time,'%Y-%m-%d %H:%M:%S')
            # if (cutoff_date-cur_time).days<30:
            #     continue
            # if (cutoff_date.date()-cur_time.date()).days>120:  #四个月之内
            #     continue
            # prev_time = datetime.strptime(seq[idx+1][1], '%Y-%m-%d %H:%M:%S')
            masks[cnt] = 1
            type_ids[cnt] = action_type

            #mask app to predict
            app_id = self.vocab_dic.get(app)
            if app_id == None:
                app_id = 1
            
            if random.random()<self.conf['mlm_prob']:
                mask_label_ids[cnt] = app_id  #预测标签

                if random.random() < 0.8:
                    app_ids[cnt] = unk_id  # NOTE 80%的 mask, 理论需要mask_id,因为序列中没有unk_id,用unk_id代替 
                elif random.random() <0.5:
                    app_ids[cnt] = app_id # 10%原始
                else:  
                    sample_item = random.sample(list(self.vocab_dic),1)[0] #10%其他
                    app_ids[cnt] = self.vocab_dic.get(sample_item)
            else:
                app_ids[cnt] = app_id

            # app_ids[cnt] = self.vocab_dic.get(app,unk_id)
            # days = np.searchsorted(xr,(cur_time.date() - prev_time.date()).days, side='right') # 0 for pad
            # days = np.searchsorted(xr,(cutoff_date.date() - cur_time.date()).days, side='right') # 0 for pad
            days = (cutoff_date.date() - cur_time.date()).days # 0 for pad
            days = max(days, 0)
            days = min(days, 92)
            app_time_ids[cnt] = 92 - days # 更合理方式：cur_time - start_date, 后面再改
            cnt +=1
        return (keep_app_ids, torch.tensor(app_ids), torch.tensor(type_ids), torch.tensor(app_time_ids), torch.tensor(masks), torch.tensor(mask_label_ids),torch.tensor(labels))


class AdAppMaskDatasetf(Dataset):
    def __init__(self, df, vocab_dic, conf):
        super().__init__()
        self.conf = conf
        self.df = df
        self.vocab_dic = vocab_dic
      
    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):

        # install_max_seq_len = self.conf['install_max_seq_len']
        # uninstall_max_seq_len = self.conf['uninstall_max_seq_len']
    
        # in_app_ids =  np.zeros(install_max_seq_len, dtype=np.int32)
        # un_app_ids =  np.zeros(uninstall_max_seq_len, dtype=np.int32)

        max_seq_len = self.conf['max_seq_len']
        max_seq_len = max_seq_len -1  # keep 1 position for app retention 
        vocab_size = self.conf['embedding']['app_vocab_size'] # -1 exclude pad if necessary

        app_ids = np.zeros(max_seq_len, dtype=np.int32)
        app_time_ids = np.zeros(max_seq_len, dtype=np.int32)
        type_ids = np.zeros(max_seq_len,dtype=np.int32)
        cate_ids = np.zeros(max_seq_len,dtype=np.int32)
        masks = np.zeros(max_seq_len)  # mask attention
        labels = np.zeros(1, dtype=np.float32)  #默认为0
        mask_label_ids = np.zeros(max_seq_len,dtype=np.int32)-1 #默认为-1

        keep_app_ids = torch.zeros(vocab_size, dtype=torch.float)
    
        # labels[0] = self.df.iloc[i]['label']
        unk_id = self.vocab_dic['unk']

        keep_apps = self.df.iloc[i]['pack_keep_name'].split(',')
        app_setbits = torch.tensor([self.vocab_dic.get(app,unk_id) for app in keep_apps])
        keep_app_ids.index_fill_(dim=0,index=app_setbits,value=1.0)
        # assert not torch.equal(keep_app_ids, torch.zeros(keep_app_ids.shape, dtype=keep_app_ids.dtype)), keep_apps
        
        # if self.is_training:
        #      keep_app_ids = torch.mul(self.noise_func.sample(keep_app_ids.shape),keep_app_ids)

        # install and uninstall
        ins_app = self.df.iloc[i]['install_seq'].split(',')
        ins_time = self.df.iloc[i]['install_time'].split(',')
        ins_cate = self.df.iloc[i]['install_cate'].split(',')
        # ins_time = list(map(lambda x: time.strptime(x, '%Y-%m-%d %H:%M:%S'),ins_time))
        uns_app = self.df.iloc[i]['uninstall_seq'].split(',')
        uns_time = self.df.iloc[i]['uninstall_time'].split(',')
        uns_cate = self.df.iloc[i]['uninstall_cate'].split(',')
        # cutoff_date = datetime.strptime(self.df.iloc[i]['cutoff_date'],'%Y%m%d')
        cutoff_date = datetime.strptime("20220901",'%Y%m%d')

        ins_seq = list(zip(ins_app, ins_time, [2]*len(ins_app), ins_cate))  #  2 for install action-type
        uns_seq = list(zip(uns_app, uns_time, [3]*len(uns_app), uns_cate))  #  3 for uninstall action-type
        seq = ins_seq + uns_seq
        seq = sorted(seq, key=operator.itemgetter(1))[::-1][:max_seq_len] #降序排列

        seq.append(seq[-1]) # only for code friendly 
        # retention app 
        xr = self.conf['embedding']['start_time_discrete_list']
        cnt = 0
        for idx, (app, app_time, action_type, app_cate) in enumerate(seq[:-1]):
            if app_time == "unk":
                app_time = "2022-07-01 00:00:00"
            cur_time = datetime.strptime(app_time,'%Y-%m-%d %H:%M:%S')
            
            masks[cnt] = 1
            type_ids[cnt] = action_type
            cate_ids[cnt] = int(app_cate) # NOTE category save as id

            #mask app to predict
            app_id = self.vocab_dic.get(app)
            if app_id == None:
                app_id = 1
            
            if random.random()<self.conf['mlm_prob']:
                mask_label_ids[cnt] = app_id  #预测标签

                if random.random() < 0.8:
                    app_ids[cnt] = unk_id  # NOTE 80%的 mask, 理论需要mask_id,因为序列中没有unk_id,用unk_id代替 
                elif random.random() <0.5:
                    app_ids[cnt] = app_id # 10%原始
                else:  
                    sample_item = random.sample(list(self.vocab_dic),1)[0] #10%其他
                    app_ids[cnt] = self.vocab_dic.get(sample_item)
            else:
                app_ids[cnt] = app_id

            # app_ids[cnt] = self.vocab_dic.get(app,unk_id)
            # days = np.searchsorted(xr,(cur_time.date() - prev_time.date()).days, side='right') # 0 for pad
            # days = np.searchsorted(xr,(cutoff_date.date() - cur_time.date()).days, side='right') # 0 for pad
            days = (cutoff_date.date() - cur_time.date()).days # 0 for pad
            days = max(days, 0)
            days = min(days, 92)
            app_time_ids[cnt] = 92 - days # 更合理方式：cur_time - start_date, 后面再改
            cnt +=1
        return (keep_app_ids, torch.tensor(app_ids), torch.tensor(type_ids), torch.tensor(app_time_ids), torch.tensor(cate_ids), torch.tensor(masks), torch.tensor(mask_label_ids),torch.tensor(labels))


class AppMaskFinetuneDataset(Dataset):
    def __init__(self, df, vocab_dic, conf):
        super().__init__()
        self.conf = conf
        self.df = df
        self.vocab_dic = vocab_dic
      
    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):

        # install_max_seq_len = self.conf['install_max_seq_len']
        # uninstall_max_seq_len = self.conf['uninstall_max_seq_len']
    
        # in_app_ids =  np.zeros(install_max_seq_len, dtype=np.int32)
        # un_app_ids =  np.zeros(uninstall_max_seq_len, dtype=np.int32)

        max_seq_len = self.conf['max_seq_len']
        max_seq_len = max_seq_len -1  # keep 1 position for app retention 
        vocab_size = self.conf['embedding']['app_vocab_size'] # -1 exclude pad if necessary

        app_ids = np.zeros(max_seq_len, dtype=np.int32)
        app_time_ids = np.zeros(max_seq_len, dtype=np.int32)
        type_ids = np.zeros(max_seq_len,dtype=np.int32)
        masks = np.zeros(max_seq_len)  # mask attention
        mask_label_ids = np.zeros(max_seq_len,dtype=np.int32)-1 #默认为-1
        keep_app_ids = torch.zeros(vocab_size, dtype=torch.float)

        # for finetune classifier
        uids = np.zeros(1, dtype=np.float32)
        aids = np.zeros(1, dtype=np.float32)
        labels = np.zeros(1, dtype=np.float32)  #默认为0
    
        uids[0] = self.df.iloc[i]['uid']
        aids[0] = self.df.iloc[i]['app']
        labels[0] = self.df.iloc[i]['label']

        unk_id = self.vocab_dic['unk']

        keep_apps = self.df.iloc[i]['pack_keep_name'].split(',')
        app_setbits = torch.tensor([self.vocab_dic.get(app,unk_id) for app in keep_apps])
        keep_app_ids.index_fill_(dim=0,index=app_setbits,value=1.0)
        # assert not torch.equal(keep_app_ids, torch.zeros(keep_app_ids.shape, dtype=keep_app_ids.dtype)), keep_apps
        
        # if self.is_training:
        #      keep_app_ids = torch.mul(self.noise_func.sample(keep_app_ids.shape),keep_app_ids)

        # install and uninstall
        ins_app = self.df.iloc[i]['install_seq'].split(',')
        ins_time = self.df.iloc[i]['install_time'].split(',')
        # ins_time = list(map(lambda x: time.strptime(x, '%Y-%m-%d %H:%M:%S'),ins_time))
        uns_app = self.df.iloc[i]['uninstall_seq'].split(',')
        uns_time = self.df.iloc[i]['uninstall_time'].split(',')
        cutoff_date = datetime.strptime(self.df.iloc[i]['cutoff_date'],'%Y%m%d')
        
        ins_seq = list(zip(ins_app, ins_time, [2]*len(ins_app)))  #  2 for install action-type
        uns_seq = list(zip(uns_app, uns_time, [3]*len(uns_app)))  #  3 for uninstall action-type
        seq = ins_seq + uns_seq
        seq = sorted(seq, key=operator.itemgetter(1))[::-1][:max_seq_len] #降序排列

        seq.append(seq[-1]) # only for code friendly 
        # retention app 
        # xr = self.conf['embedding']['start_time_discrete_list']
        cnt = 0
        for idx, (app, app_time, action_type) in enumerate(seq[:-1]):
            cur_time = datetime.strptime(app_time,'%Y-%m-%d %H:%M:%S')
            
            masks[cnt] = 1
            type_ids[cnt] = action_type

            #mask app to predict
            
            if random.random()<self.conf['mlm_prob']:
                mask_label_ids[cnt] = self.vocab_dic.get(app)  #预测标签

                if random.random() < 0.8:
                    app_ids[cnt] = unk_id  # NOTE 80%的 mask, 理论需要mask_id,因为序列中没有unk_id,用unk_id代替 
                elif random.random() <0.5:
                    app_ids[cnt] = self.vocab_dic.get(app) # 10%原始
                else:  
                    sample_item = random.sample(list(self.vocab_dic),1)[0] #10%其他
                    app_ids[cnt] = self.vocab_dic.get(sample_item)
            else:
                app_ids[cnt] = self.vocab_dic.get(app)

            # app_ids[cnt] = self.vocab_dic.get(app,unk_id)
            # days = np.searchsorted(xr,(cur_time.date() - prev_time.date()).days, side='right') # 0 for pad
            # days = np.searchsorted(xr,(cutoff_date.date() - cur_time.date()).days, side='right') # 0 for pad
            days = (cutoff_date.date() - cur_time.date()).days # 0 for pad
            days = max(days, 0)
            days = min(days, 92)
            app_time_ids[cnt] = 92 - days # 更合理方式：cur_time - start_date, 后面再改
            cnt +=1
        
        return (keep_app_ids, torch.tensor(app_ids), torch.tensor(type_ids), torch.tensor(app_time_ids), torch.tensor(masks), torch.tensor(mask_label_ids), torch.tensor(uids), torch.tensor(aids), torch.tensor(labels))


class AdAppMaskDatasetABC(Dataset):
    def __init__(self, df, vocab_dic, conf, is_training=True):
        super().__init__()
        self.df = df
        self.vocab_dic = vocab_dic
        self.conf = conf
        self.is_training = is_training

    def __len__(self):
        return len(self.df)

    @staticmethod
    def split(value):
        if value is None or pd.isna(value) or str(value) in ('', 'unk'):
            return []
        return str(value).split(',')

    @staticmethod
    def timestamp(value):
        value = str(value)
        for fmt in ('%Y-%m-%d %H:%M:%S', '%Y%m%d %H:%M:%S', '%Y-%m-%d', '%Y%m%d'):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                pass
        return datetime.fromisoformat(value)

    def app_id(self, value):
        if value in self.vocab_dic:
            return self.vocab_dic[value]
        if str(value).isdigit() and int(value) < self.conf['embedding']['app_vocab_size']:
            return int(value)
        return self.vocab_dic['unk']

    def time_id(self, timestamp, cutoff):
        limit = self.conf['embedding']['start_time_vocab_size'] - 1
        days = max(0, (cutoff.date() - timestamp.date()).days)
        return max(1, limit - min(days, limit - 1))

    def launch(self, row):
        apps = self.split(row.get('open_seq'))
        times = self.split(row.get('open_time'))
        categories = self.split(row.get('open_cate'))
        if not self.conf['train']['with_cate']:
            categories = ['0'] * len(apps)
        if not categories and apps:
            app_categories = self.conf.get('app_cate_map', {})
            categories = [app_categories.get(app) for app in apps]
            if any(category is None for category in categories):
                raise ValueError('open_cate or app_cate_map is required')
        if len(apps) != len(times) or len(apps) != len(categories):
            raise ValueError('open_seq, open_time and open_cate must have equal lengths')
        records = [(self.app_id(app), self.timestamp(time), 0 if category == 'unk' else int(category))
                   for app, time, category in zip(apps, times, categories)
                   if app not in ('', 'unk') and time not in ('', 'unk')]
        return sorted(records, key=lambda record: record[1])

    def interactions(self, row):
        records = []
        for action, name in ((2, 'install'), (3, 'uninstall')):
            apps = self.split(row.get(name + '_seq'))
            times = self.split(row.get(name + '_time'))
            categories = self.split(row.get(name + '_cate'))
            if len(apps) != len(times):
                raise ValueError(name + '_seq and ' + name + '_time must have equal lengths')
            for index, (app, time) in enumerate(zip(apps, times)):
                if time in ('', 'unk'):
                    continue
                category = categories[index] if index < len(categories) else '0'
                records.append((self.app_id(app), self.timestamp(time), action,
                                0 if category == 'unk' else int(category)))
        return sorted(records, key=lambda record: record[1])

    def build(self, row, pretrain):
        length = self.conf['max_seq_len']
        vocab_size = self.conf['embedding']['app_vocab_size']
        all_launch = self.launch(row)
        all_interactions = self.interactions(row)
        cutoff_value = row.get('cutoff_date', self.conf.get('cutoff_date'))
        cutoff = self.timestamp(cutoff_value) if cutoff_value is not None and not pd.isna(cutoff_value) else max(
            [record[1] for record in all_launch + all_interactions], default=datetime(1970, 1, 1))
        launch_start = (pd.Timestamp(cutoff) - pd.Timedelta(days=13)).date()
        long_start = (pd.Timestamp(cutoff) - pd.DateOffset(months=3)).date()
        launch = [record for record in all_launch if launch_start <= record[1].date() <= cutoff.date()]
        interactions = [record for record in all_interactions if long_start <= record[1].date() <= cutoff.date()]
        if pretrain and self.is_training:
            split = len(launch) // 2
            history, future = launch[:split], launch[split:]
        else:
            history, future = launch, []
        history = history[-length:]
        bc_app_ids = torch.zeros(length, dtype=torch.long)
        bc_masks = torch.zeros(length, dtype=torch.long)
        bc_time_ids = torch.zeros(length, dtype=torch.long)
        bc_cate_ids = torch.zeros(length, dtype=torch.long)
        for index, (app, time, category) in enumerate(history):
            bc_app_ids[index] = app
            bc_masks[index] = int(app != 0)
            bc_time_ids[index] = self.time_id(time, cutoff)
            bc_cate_ids[index] = category
        bc_label_dist = torch.zeros(vocab_size)
        counts = Counter(app for app, _, _ in future if app > 1)
        if counts:
            app_index = list(counts)
            values = torch.log1p(torch.tensor(list(counts.values()), dtype=torch.float))
            bc_label_dist[app_index] = values / values.sum()
        long_length = length
        app_ids = torch.zeros(long_length, dtype=torch.long)
        app_time_ids = torch.zeros(long_length, dtype=torch.long)
        type_ids = torch.zeros(long_length, dtype=torch.long)
        cate_ids = torch.zeros(long_length, dtype=torch.long)
        masks = torch.zeros(long_length)
        mask_label_ids = torch.full((long_length,), -1, dtype=torch.long)
        for index, (app, time, action, category) in enumerate(interactions[-long_length:]):
            app_ids[index] = app
            app_time_ids[index] = self.time_id(time, cutoff)
            type_ids[index] = action
            cate_ids[index] = category
            masks[index] = int(app != 0)
        keep_app_ids = torch.zeros(vocab_size)
        keep = [self.app_id(app) for app in self.split(row.get('pack_keep_name'))]
        if keep:
            keep_app_ids[keep] = 1
        keep_app_ids[0] = 0
        observed_app_mask = keep_app_ids.bool().clone()
        observed = [record[0] for record in all_launch + all_interactions]
        if observed:
            observed_app_mask[observed] = True
        return (keep_app_ids, app_ids, type_ids, app_time_ids, cate_ids, masks,
                mask_label_ids, bc_app_ids, bc_masks, bc_label_dist, bc_time_ids, bc_cate_ids, observed_app_mask)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        data = self.build(row, pretrain=True)
        age = row.get('age', 0)
        age = 0 if age == 'unk' or pd.isna(age) else int(age)
        return data[:7] + (torch.zeros(1),) + data[7:10] + (torch.tensor(age),) + data[10:]


def get_appcnt_dist(app_ids, log_scale=True):
    counts = Counter(app for app in app_ids if int(app) > 1)
    if not counts:
        return {}
    values = {app: np.log1p(count) if log_scale else count for app, count in counts.items()}
    total = sum(values.values())
    return {app: value / total for app, value in values.items()}


class AdAppMaskDatasetABC_finetune(AdAppMaskDatasetABC):
    def __getitem__(self, index):
        row = self.df.iloc[index]
        data = self.build(row, pretrain=False)
        use_app = self.conf['finetune'].get('use_app', True)
        aid = self.app_id(str(row['app'])) if use_app else 0
        return data[:10] + (torch.tensor([aid]), torch.tensor([float(row['label'])])) + data[10:]


if __name__ =='__main__':
    print('----------------------------------')
    

