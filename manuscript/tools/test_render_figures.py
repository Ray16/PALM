"""Checks that the redesigned comparisons retain the recorded evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import render_figures as figures


class FigureEvidenceTests(unittest.TestCase):
    def test_corrupted_observations_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evidence = root / 'evidence'
            evidence.mkdir()
            (evidence/'figure_observations.json').write_text('{}')
            (evidence/'figure_provenance.json').write_text(json.dumps({'sha256': 'incorrect'}))
            with patch.object(figures, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    figures.load_data()

    def test_quality_axes_retain_every_mean_and_uncertainty_bar(self):
        data = figures.load_data()
        # Identical bounds are used for all six panels. No mean or SD is cropped.
        keys = set()
        for row in data['quality']:
            key = (row['dataset'], row['method'], row['degree'], row['metric'])
            self.assertNotIn(key, keys)
            keys.add(key)
            low, high = (.35, 1.03) if row['metric']=='global_relative' else (.10, .60)
            self.assertGreaterEqual(row['mean']-row['sd'], low)
            self.assertLessEqual(row['mean']+row['sd'], high)
        self.assertEqual(len(keys), 60)

    def test_agreement_cells_are_exact_counts_and_intervals_contain_mean(self):
        for row in figures.load_data()['deployment']:
            count = row['agreement'] * row['instances']
            self.assertAlmostEqual(count, round(count))
            self.assertEqual(row['instances'], 20)
            self.assertLessEqual(row['ci'][0], row['mean_bias'])
            self.assertGreaterEqual(row['ci'][1], row['mean_bias'])

    def test_rendered_pdf_text_is_18_pt_without_latex_rescaling(self):
        import fitz
        paper = figures.ROOT/'paper'
        # Verify the inclusion width, not merely the font settings in Python.
        sources = (paper/'manuscript.tex').read_text() + (paper/'results_systematic.tex').read_text()
        for name in ['concept', 'fidelity', 'quality', 'cpu_scaling', 'deployment']:
            self.assertIn(r'\includegraphics[width=6.5in]{systematic/'+name+'.pdf}', sources)
            doc = fitz.open(paper/'figures/systematic'/f'{name}.pdf')
            self.assertAlmostEqual(doc[0].rect.width, 6.5*72, places=2)
            spans = [s for b in doc[0].get_text('dict')['blocks'] if 'lines' in b
                     for line in b['lines'] for s in line['spans'] if s['text'].strip()]
            self.assertTrue(spans)
            for span in spans:
                self.assertAlmostEqual(span['size'], 18, places=2)
            self.assertLessEqual(doc[0].rect.height/72, 7.6+.001)


if __name__ == '__main__':
    unittest.main()
