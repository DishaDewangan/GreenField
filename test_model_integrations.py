import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import app


def image_upload(color):
    stream = io.BytesIO()
    Image.new('RGB', (224, 224), color).save(stream, format='PNG')
    stream.seek(0)
    return stream


class UpdatedModelIntegrationTests(unittest.TestCase):
    def test_crop_result_uses_exported_model_output_and_metric(self):
        inputs = {
            'N': '104',
            'P': '18',
            'K': '30',
            'temperature': '23.603016',
            'humidity': '60.3',
            'ph': '6.7',
            'rainfall': '140.91',
        }
        expected_crop = app.predict_crop(inputs)
        expected_accuracy = float(app.crop_recommendation_metrics['test_accuracy']) * 100

        with patch.object(app, '_record_activity'), patch.object(
            app, '_crop_explanation',
            return_value={'method': 'test', 'contributions': []},
        ), patch.object(app, '_crop_counterfactuals', return_value=[]):
            response = app.app.test_client().post('/crop-predict', data=inputs)

        body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(f'Grow {expected_crop}.', body)
        self.assertIn(app.crop_recommendation_model_name, body)
        self.assertIn(f'{expected_accuracy:.3f}%', body)

    def test_soil_result_uses_exported_densenet_output(self):
        model = app._get_soil_model()
        self.assertIsNotNone(model)
        self.assertEqual(app.soil_model_name, 'DenseNet121')

        with tempfile.TemporaryDirectory() as upload_dir:
            sample_path = Path(upload_dir) / 'expected.png'
            Image.new('RGB', (224, 224), (120, 80, 40)).save(sample_path)
            expected_soil, _, _, _ = app.model_predict(sample_path, model)

            with patch.dict(app.app.config, {'UPLOAD_FOLDER': upload_dir}), patch.object(
                app, '_record_activity'
            ):
                response = app.app.test_client().post(
                    '/soil-predict',
                    data={'soil_image': (image_upload((120, 80, 40)), 'soil.png')},
                    content_type='multipart/form-data',
                )

        body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(f'{expected_soil} soil', body)
        self.assertIn('DenseNet121', body)
        self.assertIn('94.06%', body)
        self.assertIn('Soil probability breakdown', body)
        self.assertIn('soil_gradcam_', body)

    def test_disease_result_uses_checkpoint_class_and_probabilities(self):
        classifier = app.get_disease_pipeline()
        self.assertIsNotNone(classifier)
        self.assertEqual(classifier.model_name, 'ResNet50')
        self.assertAlmostEqual(classifier.test_accuracy, 0.9971)
        self.assertEqual(classifier.test_examples, 3096)
        sample = Image.new('RGB', (224, 224), (45, 125, 48))
        expected_prediction = classifier(sample)[0]
        explanation = classifier.grad_cam(
            sample, classifier.labels.index(expected_prediction['label'])
        )
        self.assertEqual(explanation.size, sample.size)

        with patch.object(app, '_record_activity'), patch.object(
            app, 'save_grad_cam', return_value=None
        ), patch.object(
            app, 'analyze_lesions', return_value={'available': False, 'overlay': None}
        ), patch.object(app, 'save_lesion_overlay', return_value=None):
            response = app.app.test_client().post(
                '/disease-predict',
                data={'file': (image_upload((45, 125, 48)), 'leaf.png')},
                content_type='multipart/form-data',
            )

        body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(expected_prediction['label'], body)
        self.assertIn(f"{expected_prediction['score'] * 100:.2f}%", body)
        self.assertIn(
            'Model:</strong> ResNet50 · <strong>Test accuracy:</strong> 99.71% (3096 test images)',
            body,
        )

    def test_unavailable_models_do_not_return_fallback_predictions(self):
        crop_inputs = {
            'N': '80',
            'P': '60',
            'K': '40',
            'temperature': '25',
            'humidity': '65',
            'ph': '6.5',
            'rainfall': '120',
        }
        with patch.object(app, 'crop_recommendation_model', None):
            crop_response = app.app.test_client().post('/crop-predict', data=crop_inputs)
        self.assertEqual(crop_response.status_code, 503)
        self.assertNotIn(b'Grow ', crop_response.data)

        with patch.object(app, 'pipe', False):
            disease_response = app.app.test_client().post(
                '/disease-predict',
                data={'file': (image_upload((45, 125, 48)), 'leaf.png')},
                content_type='multipart/form-data',
            )
        self.assertEqual(disease_response.status_code, 503)

        with tempfile.TemporaryDirectory() as upload_dir, patch.dict(
            app.app.config, {'UPLOAD_FOLDER': upload_dir}
        ), patch.object(app, '_get_soil_model', return_value=None):
            soil_response = app.app.test_client().post(
                '/soil-predict',
                data={'soil_image': (image_upload((120, 80, 40)), 'soil.png')},
                content_type='multipart/form-data',
            )
        self.assertEqual(soil_response.status_code, 503)


if __name__ == '__main__':
    unittest.main()
