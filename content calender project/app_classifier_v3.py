from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import json
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Load v3 mid-focused model
classifier = joblib.load('performance_classifier_v3.pkl')
scaler = joblib.load('scaler_classifier_v3.pkl')
feature_columns = joblib.load('feature_columns_classifier_v3.pkl')
numeric_features = joblib.load('numeric_features_classifier_v3.pkl')

with open('classifier_config_v3.json', 'r') as f:
    config = json.load(f)

def extract_features_v3(platform, post_type, date_str, hashtags, duration):
    """Extract features with v3 improvements"""

    date_obj = datetime.strptime(date_str, '%Y-%m-%d')
    month = date_obj.month
    day = date_obj.day
    day_of_week = date_obj.weekday()
    is_weekend = 1 if day_of_week in [5, 6] else 0
    week_of_month = (day - 1) // 7 + 1
    quarter = (month - 1) // 3 + 1

    # Month period
    if day <= 10:
        month_period = 'Early'
    elif day <= 20:
        month_period = 'Mid'
    else:
        month_period = 'Late'

    hashtag_count = len([h for h in hashtags.split() if h.startswith('#')])
    has_hashtags = 1 if hashtag_count > 0 else 0

    # More granular hashtag quality
    if hashtag_count == 0:
        hashtag_quality = 'None'
    elif hashtag_count == 1:
        hashtag_quality = 'VeryLow'
    elif hashtag_count == 2:
        hashtag_quality = 'Low'
    elif hashtag_count <= 4:
        hashtag_quality = 'MidLow'
    elif hashtag_count <= 7:
        hashtag_quality = 'Optimal'
    elif hashtag_count <= 10:
        hashtag_quality = 'MidHigh'
    else:
        hashtag_quality = 'High'

    # More granular duration category
    if duration == 0:
        duration_category = 'Image'
    elif duration < 10:
        duration_category = 'VeryShort'
    elif duration < 20:
        duration_category = 'Short'
    elif duration <= 30:
        duration_category = 'Optimal'
    elif duration <= 45:
        duration_category = 'MidLong'
    elif duration <= 60:
        duration_category = 'Long'
    else:
        duration_category = 'VeryLong'

    # Reach potential score
    score = 0
    if platform == 'Instagram':
        if post_type == 'reel' and is_weekend:
            score += 3
        elif post_type == 'reel':
            score += 2
        elif is_weekend:
            score += 1

        if 5 <= hashtag_count <= 10:
            score += 2
        elif 3 <= hashtag_count < 5:
            score += 1
    else:  # LinkedIn
        if not is_weekend:
            score += 2
        else:
            score -= 1

        if 3 <= hashtag_count <= 5:
            score += 2
        elif 1 <= hashtag_count < 3:
            score += 1

    reach_potential_score = score

    # Posting time quality
    if platform == 'Instagram':
        if post_type == 'reel' and day_of_week in [5, 6]:
            posting_time_quality = 'Perfect'
        elif day_of_week in [5, 6]:
            posting_time_quality = 'Good'
        else:
            posting_time_quality = 'Average'
    else:
        if day_of_week not in [5, 6]:
            posting_time_quality = 'Perfect'
        else:
            posting_time_quality = 'Poor'

    # Hashtag platform match (more granular)
    if platform == 'Instagram':
        if 5 <= hashtag_count <= 10:
            hashtag_platform_match = 'Optimal'
        elif hashtag_count == 4 or hashtag_count == 11:
            hashtag_platform_match = 'NearOptimal'
        elif hashtag_count > 0:
            hashtag_platform_match = 'Suboptimal'
        else:
            hashtag_platform_match = 'None'
    else:
        if 3 <= hashtag_count <= 5:
            hashtag_platform_match = 'Optimal'
        elif hashtag_count == 2 or hashtag_count == 6:
            hashtag_platform_match = 'NearOptimal'
        elif hashtag_count > 0:
            hashtag_platform_match = 'Suboptimal'
        else:
            hashtag_platform_match = 'None'

    return {
        'Platform': platform,
        'Post type': post_type,
        'Duration (sec)': duration,
        'Month': month,
        'Day': day,
        'DayOfWeek': day_of_week,
        'Is_Weekend': is_weekend,
        'Week_of_Month': week_of_month,
        'Quarter': quarter,
        'Hashtag_Count': hashtag_count,
        'Has_Hashtags': has_hashtags,
        'Hashtag_Quality': hashtag_quality,
        'Duration_Category': duration_category,
        'Posting_Time_Quality': posting_time_quality,
        'Hashtag_Platform_Match': hashtag_platform_match,
        'Month_Period': month_period,
        'Reach_Potential_Score': reach_potential_score
    }

def create_interaction_features_v3(df):
    """Create all interaction features for v3"""

    if 'Duration (sec)' in df.columns:
        df['Duration_Squared'] = df['Duration (sec)'] ** 2
        df['Duration_Log'] = np.log1p(df['Duration (sec)'])
        post_type_cols = [col for col in df.columns if col.startswith('Post type_')]
        for pt_col in post_type_cols:
            df[f'Duration_x_{pt_col}'] = df['Duration (sec)'] * df[pt_col]

    if 'Is_Weekend' in df.columns:
        post_type_cols = [col for col in df.columns if col.startswith('Post type_')]
        for pt_col in post_type_cols:
            df[f'Weekend_x_{pt_col}'] = df['Is_Weekend'] * df[pt_col]
        platform_cols = [col for col in df.columns if col.startswith('Platform_')]
        for plat_col in platform_cols:
            df[f'Weekend_x_{plat_col}'] = df['Is_Weekend'] * df[plat_col]

    if 'Hashtag_Count' in df.columns:
        df['Hashtag_Squared'] = df['Hashtag_Count'] ** 2
        df['Hashtag_Cubed'] = df['Hashtag_Count'] ** 3
        df['Hashtag_Log'] = np.log1p(df['Hashtag_Count'])
        post_type_cols = [col for col in df.columns if col.startswith('Post type_')]
        for pt_col in post_type_cols:
            df[f'Hashtag_x_{pt_col}'] = df['Hashtag_Count'] * df[pt_col]
        platform_cols = [col for col in df.columns if col.startswith('Platform_')]
        for plat_col in platform_cols:
            df[f'Hashtag_x_{plat_col}'] = df['Hashtag_Count'] * df[plat_col]

    if 'Month' in df.columns:
        df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        post_type_cols = [col for col in df.columns if col.startswith('Post type_')]
        for pt_col in post_type_cols:
            df[f'Month_x_{pt_col}'] = df['Month'] * df[pt_col]

    if 'DayOfWeek' in df.columns:
        df['DayOfWeek_Squared'] = df['DayOfWeek'] ** 2
        df['DayOfWeek_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
        df['DayOfWeek_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)

    if 'Reach_Potential_Score' in df.columns:
        df['ReachScore_Squared'] = df['Reach_Potential_Score'] ** 2
        platform_cols = [col for col in df.columns if col.startswith('Platform_')]
        for plat_col in platform_cols:
            df[f'ReachScore_x_{plat_col}'] = df['Reach_Potential_Score'] * df[plat_col]

    return df

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/config', methods=['GET'])
def get_config():
    """Return configuration"""
    return jsonify({
        'platforms': config['platforms'],
        'post_types': config['post_types'],
        'classes': config['classes'],
        'thresholds': config['thresholds'],
        'model_version': config['model_version'],
        'improvements_over_v2': config['improvements_over_v2']
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict with v3 mid-focused model"""
    try:
        data = request.json

        platform = data.get('platform')
        post_type = data.get('post_type')
        date_str = data.get('date')
        hashtags = data.get('hashtags', '')
        duration = float(data.get('duration', 0))

        valid_types = config['post_types'].get(platform, [])
        if post_type not in valid_types:
            return jsonify({
                'success': False,
                'error': f'Invalid post type "{post_type}" for {platform}'
            }), 400

        # Extract features
        features_dict = extract_features_v3(platform, post_type, date_str, hashtags, duration)
        input_data = pd.DataFrame([features_dict])

        # Encode
        input_encoded = pd.get_dummies(
            input_data, 
            columns=['Platform', 'Post type', 'Hashtag_Quality', 'Duration_Category', 
                     'Posting_Time_Quality', 'Hashtag_Platform_Match', 'Month_Period'],
            drop_first=False
        )

        # Create interactions
        input_encoded = create_interaction_features_v3(input_encoded)

        # Align with training features
        for col in feature_columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0

        input_encoded = input_encoded[feature_columns]

        # Scale
        input_encoded[numeric_features] = scaler.transform(input_encoded[numeric_features])

        # Predict
        prediction_class = classifier.predict(input_encoded)[0]
        prediction_proba = classifier.predict_proba(input_encoded)[0]

        class_map = {0: 'Low', 1: 'Mid', 2: 'High'}
        predicted_performance = class_map[prediction_class]

        probabilities = {
            'Low': round(float(prediction_proba[0]) * 100, 1),
            'Mid': round(float(prediction_proba[1]) * 100, 1),
            'High': round(float(prediction_proba[2]) * 100, 1)
        }

        # Get thresholds
        thresholds = config['thresholds']
        if predicted_performance == 'Low':
            reach_range = f"≤ {int(thresholds['low_max'])} users"
        elif predicted_performance == 'Mid':
            reach_range = f"{int(thresholds['low_max'])} - {int(thresholds['mid_max'])} users"
        else:
            reach_range = f"> {int(thresholds['mid_max'])} users"

        # Badge
        badges = {
            'Low': {'emoji': '📉', 'color': '#dc3545'},
            'Mid': {'emoji': '📊', 'color': '#ffc107'},
            'High': {'emoji': '🚀', 'color': '#28a745'}
        }
        badge = badges[predicted_performance]

        # Enhanced recommendations
        recommendations = []
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')

        reach_score = features_dict['Reach_Potential_Score']

        if predicted_performance == 'Low':
            recommendations.append("⚠️ Low performance predicted. Key improvements:")
            if features_dict['Hashtag_Platform_Match'] == 'None':
                recommendations.append(f"   • Critical: Add hashtags! ({platform}: {5 if platform == 'Instagram' else 3}-{10 if platform == 'Instagram' else 5} recommended)")
            elif features_dict['Hashtag_Platform_Match'] == 'Suboptimal':
                recommendations.append(f"   • Adjust hashtag count (currently {features_dict['Hashtag_Count']})")
            if reach_score < 2:
                recommendations.append("   • Poor timing and strategy combination (reach score: {})".format(reach_score))

        elif predicted_performance == 'Mid':
            recommendations.append("📊 Mid performance predicted (71% recall). To reach High:")
            if features_dict['Hashtag_Platform_Match'] == 'NearOptimal':
                recommendations.append("   • You're close! Adjust hashtags by 1-2")
            elif features_dict['Hashtag_Platform_Match'] == 'Optimal':
                recommendations.append("   • ✅ Hashtag count is optimal!")
            if reach_score >= 3:
                recommendations.append(f"   • ✅ Good reach potential (score: {reach_score})")
            else:
                recommendations.append(f"   • Consider better timing (score: {reach_score})")
            recommendations.append("   • Small tweaks can push you to High!")

        else:  # High
            recommendations.append("🚀 High performance predicted!")
            if reach_score >= 4:
                recommendations.append(f"   • Excellent strategy (reach score: {reach_score})!")
            if features_dict['Hashtag_Platform_Match'] == 'Optimal':
                recommendations.append("   • Perfect hashtag strategy!")
            recommendations.append("   • Keep this winning combination!")

        return jsonify({
            'success': True,
            'predicted_performance': predicted_performance,
            'performance_badge': badge,
            'reach_range': reach_range,
            'probabilities': probabilities,
            'confidence': round(float(max(prediction_proba)) * 100, 1),
            'reach_potential_score': reach_score,
            'input_summary': {
                'platform': platform,
                'post_type': post_type,
                'date': date_str,
                'month': date_obj.strftime('%B'),
                'day_of_week': date_obj.strftime('%A'),
                'is_weekend': 'Yes' if features_dict['Is_Weekend'] else 'No',
                'hashtag_count': features_dict['Hashtag_Count'],
                'hashtag_quality': features_dict['Hashtag_Quality'],
                'hashtag_platform_match': features_dict['Hashtag_Platform_Match'],
                'duration': duration,
                'posting_time_quality': features_dict['Posting_Time_Quality']
            },
            'recommendations': recommendations
        })

    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 400

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Return model metadata"""
    return jsonify({
        'model_type': config['model_type'],
        'model_version': config['model_version'],
        'performance': config['performance'],
        'improvements_over_v2': config['improvements_over_v2'],
        'algorithm': config['algorithm'],
        'mid_focus_techniques': config['mid_focus_techniques']
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
