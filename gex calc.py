import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from datetime import datetime

def calculate_gamma(S, K, T, r, sigma):
    """Calculates Option Gamma using Black-Scholes."""
    if T <= 0 or sigma <= 0 or S <= 0: return 0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    return gamma

def get_gex_total(df, spot, T, r, is_call=True):
    """Calculates GEX for a dataframe of calls or puts."""
    oi_col = 'openInterest' if 'openInterest' in df.columns else 'open_interest'
    if oi_col not in df.columns: return 0
    
    # Calculate Gamma for each strike
    gammas = df.apply(lambda row: calculate_gamma(
        spot, row['strike'], T, r, row['impliedVolatility']
    ), axis=1)
    
    # GEX = OI * Gamma * 100 * Spot * Direction (+1 Call, -1 Put)
    direction = 1 if is_call else -1
    return (df[oi_col] * gammas * 100 * spot * direction).sum()

def run_10_month_gex():
    print("--- Pro Option GEX Terminal (10-Month View) ---")
    while True:
        symbol = input("\nEnter Ticker Symbol (or type 'EXIT'): ").upper()
        if symbol == 'EXIT': break
        
        try:
            ticker = yf.Ticker(symbol)
            spot = ticker.fast_info['last_price']
            expirations = ticker.options[:10] # Expanded to 10
            
            if not expirations:
                print(f"No options found for {symbol}.")
                continue

            print(f"\nAnalyzing {symbol} | Spot: ${spot:.2f}")
            compiled_data = []

            for date in expirations:
                dte = (datetime.strptime(date, '%Y-%m-%d') - datetime.now()).days
                T = max(dte, 1) / 365.0
                
                chain = ticker.option_chain(date)
                c_gex = get_gex_total(chain.calls, spot, T, 0.045)
                p_gex = get_gex_total(chain.puts, spot, T, 0.045, is_call=False)
                total_monthly_gex = c_gex + p_gex
                
                compiled_data.append({
                    'Expiration': date,
                    'GEX_Millions': round(total_monthly_gex / 1_000_000, 2)
                })
                print(f" - {date}: ${total_monthly_gex/1e6:,.2f}M")

            df = pd.DataFrame(compiled_data)
            
            # Summary Table
            print("\nSummary (Next 10 Months):")
            print(df.to_string(index=False))
            print(f"\nTotal Aggregate GEX: ${df['GEX_Millions'].sum():,.2f}M")

            # Chart
            plt.figure(figsize=(12, 6))
            colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in df['GEX_Millions']]
            plt.bar(df['Expiration'], df['GEX_Millions'], color=colors, edgecolor='black')
            plt.axhline(0, color='black', linewidth=1.2)
            plt.xticks(rotation=45)
            plt.title(f"10-Month GEX Profile: {symbol}", fontsize=14)
            plt.ylabel("GEX ($ Millions)")
            plt.tight_layout()
            
            print("\nDisplaying chart... (Close to continue)")
            plt.show()

        except Exception as e:
            print(f"Error processing {symbol}: {e}")

if __name__ == "__main__":
    run_10_month_gex()
