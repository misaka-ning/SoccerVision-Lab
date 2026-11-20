"""Data and launch guards that protect the experiment's provenance."""
import fcntl
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import yaml

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('e08',HERE/'e08.py')
e08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e08)


class Guards(unittest.TestCase):
    def fixture(self, root):
        data = root/'source'
        for split,color in (('train','red'),('val','blue')):
            (data/'images'/split).mkdir(parents=True)
            (data/'labels'/split).mkdir(parents=True)
            Image.new('RGB',(32,24),color).save(data/'images'/split/'one.png')
            (data/'labels'/split/'one.txt').write_text('0 0.5 0.5 0.2 0.2\n')
        config = root/'dataset.yaml'
        config.write_text(yaml.safe_dump(dict(path=str(data),train='images/train',val='images/val',nc=1,names={0:'football'})))
        run = root/'run'
        run.mkdir()
        return data,config,run

    def test_invalid_boxes_rejected_and_empty_labels_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            label = Path(temp)/'label.txt'
            label.write_text('')
            self.assertEqual(e08.label_boxes(label),[])
            for text in ('0 nan 0.5 0.1 0.1','1 0.5 0.5 0.1 0.1',
                         '0 0.5 0.5 0 0.1','0 0.99 0.5 0.5 0.1',
                         '0 0.5 0.5 0.1 0.1\n0 0.5 0.5 0.1 0.1'):
                with self.subTest(text=text):
                    label.write_text(text)
                    with self.assertRaises(ValueError):
                        e08.label_boxes(label)

    def test_missing_label_not_treated_as_negative(self):
        with tempfile.TemporaryDirectory() as temp:
            data,_,_ = self.fixture(Path(temp))
            (data/'labels/train/one.txt').unlink()
            with self.assertRaisesRegex(ValueError,'缺失标注'):
                e08.members(data,'train')

    def test_test_split_is_refused(self):
        with self.assertRaises(ValueError):
            e08.members(Path('/never/open/test'),'test')

    def test_cross_split_duplicates_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            data,config,run = self.fixture(Path(temp))
            (data/'images/val/one.png').write_bytes((data/'images/train/one.png').read_bytes())
            with patch.object(e08,'DATA_YAML',config),self.assertRaisesRegex(ValueError,'Train/Val'):
                e08.dataset_view(run,data)

    def test_orphan_preserved_and_within_split_conflicts_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            data,config,run = self.fixture(Path(temp))
            (data/'labels/train/orphan.txt').write_text('0 0.5 0.5 0.1 0.1')
            (data/'images/train/two.png').write_bytes((data/'images/train/one.png').read_bytes())
            (data/'labels/train/two.txt').write_text('0 0.5 0.5 0.3 0.3')
            with patch.object(e08,'DATA_YAML',config):
                counts = e08.dataset_view(run,data)
            self.assertEqual(counts['train']['images'],2)
            self.assertEqual(counts['train']['exact_duplicates_within_split'],1)
            self.assertEqual(len(counts['train']['orphan_labels_not_used']),1)
            self.assertTrue((data/'labels/train/orphan.txt').is_file())
            self.assertFalse((run/'data/labels/train/orphan.txt').exists())
            self.assertTrue(e08.load(run/'data_audit.json')['within_split_duplicates'][0]['labels_differ'])
            self.assertNotIn('test',yaml.safe_load((run/'dataset.train-val.yaml').read_text()))

    def test_content_membership_and_view_mutations_refused(self):
        for mutation in ('content','member','symlink'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as temp:
                data,config,run = self.fixture(Path(temp))
                with patch.object(e08,'DATA_YAML',config):
                    e08.dataset_view(run,data)
                e08.dump(run/'protected_inputs.json',{})
                with patch.object(e08,'DATA',data):
                    self.assertTrue(e08.verify(run)['unchanged'])
                    if mutation=='content':
                        (data/'labels/train/one.txt').write_text('')
                    elif mutation=='member':
                        (data/'labels/train/new.txt').write_text('')
                    else:
                        link=run/'data/images/train/one.png'
                        link.unlink()
                        link.symlink_to(data/'images/val/one.png')
                    with self.assertRaises(ValueError):
                        e08.verify(run)

    def test_inherited_kd_disabled_and_finetuning_recipe(self):
        config=e08.training_config(Path('/tmp/e08-test'))
        self.assertIsNone(config['distill_model'])
        self.assertEqual(config['dis'],0)
        self.assertFalse(config['resume'])
        self.assertEqual((config['epochs'],config['patience'],config['lr0']),(50,15,0.0001))
        self.assertEqual((config['imgsz'],config['batch'],config['optimizer']),(640,8,'AdamW'))

    def test_shared_gpu_lock_blocks_another_experiment(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            old,here=root/'old',root/'here'
            old.mkdir();here.mkdir()
            with (old/'.training.lock').open('a') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with patch.object(e08,'E05',old),patch.object(e08,'HERE',here):
                    with self.assertRaisesRegex(ValueError,'已有 GPU'):
                        with e08.gpu_lock():
                            self.fail('lock should not have been acquired')

    def test_training_does_not_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            old,here=root/'old',root/'here'
            old.mkdir();here.mkdir()
            run=here/'run'
            (run/'train').mkdir(parents=True)
            (run/'train.yaml').write_text('frozen')
            e08.dump(run/'run_record.json',dict(status='prepared'))
            e08.dump(run/'preflight.json',dict(status='passed',train_yaml_sha256=e08.sha(run/'train.yaml')))
            with patch.object(e08,'E05',old),patch.object(e08,'HERE',here),patch.object(e08,'runtime'),patch.object(e08,'verify'):
                with self.assertRaises(FileExistsError):
                    e08.train(run)


if __name__ == '__main__':
    unittest.main()
