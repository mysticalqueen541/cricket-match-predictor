"""Regression tests for supplemental delivery training. Synthetic data only."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from datetime import date
from pathlib import Path
from unittest.mock import patch

import train_live


class SupplementalTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.archive = self.root / "archive.zip"
        self.export = self.root / "export.json"
        self.export.write_text("synthetic test export")
        def innings(team, runs):
            return {"team":team,"overs":[{"over":0,"deliveries":[{"runs":{"total":r}} for r in runs]}]}
        self.fixture={"innings":[innings("India",[1,1]),innings("Afghanistan",[2,1])]}
        with zipfile.ZipFile(self.archive,"w") as archive:
            archive.writestr("archive-id.json",json.dumps(self.fixture))
        self.priors={mid:(date(2024,1,1),"India","Afghanistan","Pune","Afghanistan",2,(0,150),(0,150)) for mid in ["archive-id","licensed-id"]}

    def test_supplement_enables_training_rows(self):
        with patch("train_live.match_priors",return_value=self.priors), patch("cricbuzz_import.load_verified_export",return_value={"licensed-id":self.fixture}) as validator:
            rows,ids,count,excluded=train_live.rows_from_archive(self.archive,self.export)
        self.assertEqual(ids,{"archive-id","licensed-id"})
        self.assertEqual(count,8)
        self.assertEqual(excluded,0)
        self.assertEqual({row[1] for row in rows["chase_win"]},ids)
        validator.assert_called_once_with(self.export,self.archive)

    def test_omitted_export_is_rejected(self):
        with patch("train_live.match_priors",return_value=self.priors):
            with self.assertRaisesRegex(ValueError,"eligible fixtures missing"):
                train_live.rows_from_archive(self.archive)

    def test_duplicate_id_is_rejected(self):
        with patch("train_live.match_priors",return_value=self.priors), patch("cricbuzz_import.load_verified_export",return_value={"archive-id":self.fixture}):
            with self.assertRaisesRegex(ValueError,"Duplicate training fixture"):
                train_live.rows_from_archive(self.archive,self.export)

    def test_source_hashes(self):
        def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
        (self.root/"career_evidence.json").write_text(json.dumps({
            "cutoff_exclusive":str(train_live.TARGET),
            "archive_sha256":sha(self.archive),
            "cricbuzz_export_sha256":sha(self.export)
        }))
        with patch("train_live.PROCESSED",self.root):
            self.assertEqual(train_live.verify_training_inputs(self.archive,self.export)["cricbuzz_export_sha256"],sha(self.export))
            with self.assertRaisesRegex(ValueError,"same authorized"):
                train_live.verify_training_inputs(self.archive)
            self.export.write_text("different export")
            with self.assertRaisesRegex(ValueError,"same authorized"):
                train_live.verify_training_inputs(self.archive,self.export)

if __name__=="__main__":
    unittest.main()
