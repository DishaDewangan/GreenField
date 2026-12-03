import unittest
from unittest.mock import patch

import app


class CropAccuracyDisplayTests(unittest.TestCase):
    def test_crop_result_shows_selected_model_test_accuracy(self):
        expected_accuracy = float(app.crop_recommendation_metrics['test_accuracy']) * 100
        self.assertAlmostEqual(
            app.crop_recommendation_test_accuracy_percent,
            expected_accuracy,
        )

        with patch.object(app, "predict_crop", return_value="coffee"), patch.object(
            app,
            "_crop_explanation",
            return_value={"method": "test", "contributions": []},
        ), patch.object(app, "_crop_counterfactuals", return_value=[]), patch.object(
            app, "_record_activity"
        ):
            response = app.app.test_client().post(
                "/crop-predict",
                data={
                    "N": "80",
                    "P": "60",
                    "K": "40",
                    "temperature": "25",
                    "humidity": "65",
                    "ph": "6.5",
                    "rainfall": "120",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Test accuracy:", response.data)
        self.assertIn(f"{expected_accuracy:.3f}%".encode(), response.data)
        self.assertNotIn(b"Test accuracy mean:", response.data)

    def test_crop_prediction_uses_exported_feature_order_and_model(self):
        features = {
            'N': 104,
            'P': 18,
            'K': 30,
            'temperature': 23.603016,
            'humidity': 60.3,
            'ph': 6.7,
            'rainfall': 140.91,
        }

        expected = app.crop_recommendation_model.predict(
            app.pd.DataFrame(
                [[features[name] for name in app.crop_recommendation_feature_names]],
                columns=app.crop_recommendation_feature_names,
            )
        )[0]

        self.assertEqual(app.predict_crop(features), expected)


if __name__ == "__main__":
    unittest.main()
