import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class GermanyPricePredictionGLM:
    """
    GLM-based price prediction for German electricity market
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.target_column = 'Germany/Luxembourg [€/MWh] Original resolutions'
        
    def load_and_prepare_data(self, filename):
        """Load and prepare the price data"""
        print("📊 Loading price data...")
        
        # Load data
        prices = pd.read_csv(filename, sep=';')
        
        # Convert date columns
        prices['Start date'] = pd.to_datetime(prices['Start date'], format='%b %d, %Y %I:%M %p', errors='coerce')
        prices['End date'] = pd.to_datetime(prices['End date'], format='%b %d, %Y %I:%M %p', errors='coerce')
        
        # Clean numeric columns (handle commas and convert to float)
        numeric_columns = prices.select_dtypes(include=['object']).columns
        for col in numeric_columns:
            if col not in ['Start date', 'End date']:
                prices[col] = prices[col].astype(str).str.replace(',', '.', regex=False)
                prices[col] = prices[col].replace('-', np.nan)
                prices[col] = pd.to_numeric(prices[col], errors='coerce')
        
        # Remove rows with missing target values
        prices = prices.dropna(subset=[self.target_column])
        
        print(f"✅ Loaded {len(prices)} records")
        print(f"📅 Date range: {prices['Start date'].min()} to {prices['Start date'].max()}")
        
        return prices
    
    def create_features(self, df):
        """Create additional features for the model"""
        print("🔧 Creating features...")
        
        # Create time-based features
        df['hour'] = df['Start date'].dt.hour
        df['day_of_week'] = df['Start date'].dt.dayofweek
        df['month'] = df['Start date'].dt.month
        df['quarter'] = df['Start date'].dt.quarter
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Create cyclical features for better pattern capture
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Rolling averages (lagged features)
        df = df.sort_values('Start date').reset_index(drop=True)
        df['price_lag_1'] = df[self.target_column].shift(1)
        df['price_lag_24'] = df[self.target_column].shift(24)  # 24 quarters = 6 hours
        df['price_ma_24'] = df[self.target_column].rolling(window=24).mean()
        df['price_ma_96'] = df[self.target_column].rolling(window=96).mean()  # 24 hours
        
        # Neighbor country price features
        neighbor_cols = [col for col in df.columns if '[€/MWh]' in col and col != self.target_column]
        
        # Calculate average neighbor price
        df['avg_neighbor_price'] = df[neighbor_cols].mean(axis=1, skipna=True)
        df['max_neighbor_price'] = df[neighbor_cols].max(axis=1, skipna=True)
        df['min_neighbor_price'] = df[neighbor_cols].min(axis=1, skipna=True)
        df['price_spread'] = df['max_neighbor_price'] - df['min_neighbor_price']
        
        # Feature columns for the model
        self.feature_columns = [
            'hour', 'day_of_week', 'month', 'quarter', 'is_weekend',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
            'price_lag_1', 'price_lag_24', 'price_ma_24', 'price_ma_96',
            'avg_neighbor_price', 'max_neighbor_price', 'min_neighbor_price', 'price_spread'
        ] + neighbor_cols[:10]  # Include top 10 neighbor countries
        
        # Remove rows with NaN values created by lagged features
        df_clean = df.dropna()
        
        print(f"✅ Created {len(self.feature_columns)} features")
        print(f"📊 Clean dataset: {len(df_clean)} records")
        
        return df_clean
    
    def split_data(self, df, test_size=0.2, random_state=42):
        """Split data into train and test sets (80:20)"""
        print(f"🔄 Splitting data: {int((1-test_size)*100)}% train, {int(test_size*100)}% test")
        
        X = df[self.feature_columns]
        y = df[self.target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=False
        )
        
        print(f"📈 Training set: {len(X_train)} samples")
        print(f"📉 Test set: {len(X_test)} samples")
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, X_train, y_train, model_type='ridge'):
        """Train the GLM model"""
        print(f"🤖 Training {model_type.upper()} model...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Choose model type
        if model_type == 'linear':
            self.model = LinearRegression()
        elif model_type == 'ridge':
            self.model = Ridge(alpha=1.0, random_state=42)
        elif model_type == 'lasso':
            self.model = Lasso(alpha=1.0, random_state=42)
        else:
            raise ValueError("Model type must be 'linear', 'ridge', or 'lasso'")
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        print("✅ Model training completed")
        
        return X_train_scaled
    
    def evaluate_model(self, X_train, X_test, y_train, y_test):
        """Evaluate model performance"""
        print("📊 Evaluating model performance...")
        
        # Scale test data
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Predictions
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        # Metrics
        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        print("\n" + "="*50)
        print("📈 MODEL PERFORMANCE METRICS")
        print("="*50)
        print(f"Training R²: {train_r2:.4f}")
        print(f"Test R²: {test_r2:.4f}")
        print(f"Training RMSE: {np.sqrt(train_mse):.4f} €/MWh")
        print(f"Test RMSE: {np.sqrt(test_mse):.4f} €/MWh")
        print(f"Training MAE: {train_mae:.4f} €/MWh")
        print(f"Test MAE: {test_mae:.4f} €/MWh")
        
        return {
            'train_r2': train_r2, 'test_r2': test_r2,
            'train_rmse': np.sqrt(train_mse), 'test_rmse': np.sqrt(test_mse),
            'train_mae': train_mae, 'test_mae': test_mae,
            'y_test': y_test, 'y_test_pred': y_test_pred
        }
    
    def plot_results(self, results):
        """Plot prediction results"""
        print("📊 Creating visualizations...")
        
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Actual vs Predicted
        plt.subplot(2, 2, 1)
        plt.scatter(results['y_test'], results['y_test_pred'], alpha=0.6)
        plt.plot([results['y_test'].min(), results['y_test'].max()], 
                [results['y_test'].min(), results['y_test'].max()], 'r--', lw=2)
        plt.xlabel('Actual Price (€/MWh)')
        plt.ylabel('Predicted Price (€/MWh)')
        plt.title(f'Actual vs Predicted Prices (R² = {results["test_r2"]:.3f})')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Residuals
        plt.subplot(2, 2, 2)
        residuals = results['y_test'] - results['y_test_pred']
        plt.scatter(results['y_test_pred'], residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Price (€/MWh)')
        plt.ylabel('Residuals (€/MWh)')
        plt.title('Residual Plot')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Feature Importance (for Ridge/Lasso)
        if hasattr(self.model, 'coef_'):
            plt.subplot(2, 2, 3)
            importance = np.abs(self.model.coef_)
            features = self.feature_columns[:len(importance)]
            sorted_idx = np.argsort(importance)[-15:]  # Top 15 features
            
            plt.barh(range(len(sorted_idx)), importance[sorted_idx])
            plt.yticks(range(len(sorted_idx)), [features[i] for i in sorted_idx])
            plt.xlabel('Absolute Coefficient Value')
            plt.title('Top 15 Feature Importance')
            plt.grid(True, alpha=0.3)
        
        # Plot 4: Price Distribution
        plt.subplot(2, 2, 4)
        plt.hist(results['y_test'], bins=50, alpha=0.7, label='Actual', density=True)
        plt.hist(results['y_test_pred'], bins=50, alpha=0.7, label='Predicted', density=True)
        plt.xlabel('Price (€/MWh)')
        plt.ylabel('Density')
        plt.title('Price Distribution Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('price_prediction_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Plots saved as 'price_prediction_results.png'")

# Main execution
if __name__ == "__main__":
    print("🔋 Germany Electricity Price Prediction with GLM")
    print("=" * 60)
    
    # Initialize predictor
    predictor = GermanyPricePredictionGLM()
    
    # Load and prepare data
    filename = 'Day-ahead_prices_202311110000_202511120100_Quarterhour (1).csv'
    df = predictor.load_and_prepare_data(filename)
    
    # Create features
    df_features = predictor.create_features(df)
    
    # Split data (80:20)
    X_train, X_test, y_train, y_test = predictor.split_data(df_features)
    
    # Train different models and compare
    models = ['linear', 'ridge', 'lasso']
    best_model = None
    best_score = -float('inf')
    
    for model_type in models:
        print(f"\n🤖 Testing {model_type.upper()} model...")
        predictor_temp = GermanyPricePredictionGLM()
        predictor_temp.feature_columns = predictor.feature_columns
        predictor_temp.target_column = predictor.target_column
        
        # Train model
        predictor_temp.train_model(X_train, y_train, model_type)
        
        # Evaluate
        results = predictor_temp.evaluate_model(X_train, X_test, y_train, y_test)
        
        if results['test_r2'] > best_score:
            best_score = results['test_r2']
            best_model = model_type
            predictor = predictor_temp
            best_results = results
    
    print(f"\n🏆 Best model: {best_model.upper()} (R² = {best_score:.4f})")
    
    # Plot results for best model
    predictor.plot_results(best_results)
    
    print("\n✅ Price prediction analysis completed!")
    print("📊 Check 'price_prediction_results.png' for visualizations")

