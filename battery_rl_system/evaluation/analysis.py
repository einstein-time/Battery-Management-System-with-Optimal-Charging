"""
Advanced analysis tools for battery management system.

This module provides comprehensive analytics for:
- Battery performance analysis
- RL policy analysis
- Degradation analysis
- Cost-benefit analysis
- Comparative analysis across algorithms
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import json


class BatteryPerformanceAnalyzer:
    """
    Comprehensive battery performance analyzer.

    Analyzes battery behavior under different charging strategies
    and provides detailed insights.
    """

    def __init__(self):
        """Initialize analyzer."""
        self.results = {}
        self.comparisons = {}

    def analyze_charging_profile(self, history: Dict[str, np.ndarray]) -> Dict:
        """
        Analyze a charging profile.

        Args:
            history: Battery history (time, soc, voltage, current, temperature)

        Returns:
            Analysis results dictionary
        """
        time = history['time']
        soc = history['soc']
        voltage = history['voltage']
        current = history['current']
        temperature = history['temperature']

        analysis = {}

        # Charging time analysis
        if len(time) > 0:
            total_time = time[-1] - time[0]
            analysis['total_charging_time'] = total_time

            # Time to reach 80% SOC
            idx_80 = np.where(soc >= 0.8)[0]
            if len(idx_80) > 0:
                analysis['time_to_80pct'] = time[idx_80[0]] - time[0]
            else:
                analysis['time_to_80pct'] = None

        # Energy analysis
        energy_charged = np.trapz(voltage * np.abs(current), time) / 3600  # Wh
        analysis['energy_charged'] = energy_charged

        # Efficiency analysis
        # Estimate energy delivered to battery (ideal)
        nominal_voltage = 3.7  # Typical for NMC
        ideal_energy = nominal_voltage * np.trapz(np.abs(current), time) / 3600
        if ideal_energy > 0:
            analysis['charging_efficiency'] = (energy_charged / ideal_energy) * 100
        else:
            analysis['charging_efficiency'] = 0.0

        # Current statistics
        analysis['avg_current'] = np.mean(np.abs(current))
        analysis['max_current'] = np.max(np.abs(current))
        analysis['current_std'] = np.std(current)

        # C-rate analysis
        nominal_capacity = 3.0  # Ah, typical
        c_rates = np.abs(current) / nominal_capacity
        analysis['avg_c_rate'] = np.mean(c_rates)
        analysis['max_c_rate'] = np.max(c_rates)

        # Temperature analysis
        temp_celsius = temperature - 273.15
        analysis['avg_temperature'] = np.mean(temp_celsius)
        analysis['max_temperature'] = np.max(temp_celsius)
        analysis['min_temperature'] = np.min(temp_celsius)
        analysis['temperature_range'] = np.max(temp_celsius) - np.min(temp_celsius)

        # Voltage analysis
        analysis['avg_voltage'] = np.mean(voltage)
        analysis['voltage_range'] = np.max(voltage) - np.min(voltage)

        # SOC progression analysis
        soc_delta = np.diff(soc)
        analysis['avg_soc_rate'] = np.mean(soc_delta) * 3600  # Per hour
        analysis['final_soc'] = soc[-1]

        return analysis

    def compare_algorithms(
        self,
        results: Dict[str, List[Dict]],
        metrics: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Compare multiple RL algorithms.

        Args:
            results: Dict mapping algorithm names to lists of episode results
            metrics: List of metrics to compare

        Returns:
            Comparison DataFrame
        """
        if metrics is None:
            metrics = [
                'mean_reward',
                'success_rate',
                'avg_charging_time',
                'charging_efficiency',
                'degradation_rate',
                'safety_violations'
            ]

        comparison_data = []

        for algorithm, episodes in results.items():
            # Aggregate statistics
            rewards = [ep.get('reward', 0) for ep in episodes]
            successes = [ep.get('success', False) for ep in episodes]
            times = [ep.get('charging_time', 0) for ep in episodes]
            efficiencies = [ep.get('efficiency', 0) for ep in episodes]
            degradations = [ep.get('degradation', 0) for ep in episodes]
            violations = [ep.get('violations', 0) for ep in episodes]

            row = {
                'algorithm': algorithm,
                'mean_reward': np.mean(rewards),
                'std_reward': np.std(rewards),
                'success_rate': np.mean(successes) * 100,
                'avg_charging_time': np.mean(times),
                'charging_efficiency': np.mean(efficiencies),
                'degradation_rate': np.mean(degradations),
                'safety_violations': np.mean(violations),
                'num_episodes': len(episodes),
            }

            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)
        return df

    def statistical_significance_test(
        self,
        results_a: List[float],
        results_b: List[float],
        test: str = 't-test'
    ) -> Dict:
        """
        Test statistical significance between two sets of results.

        Args:
            results_a: Results from algorithm A
            results_b: Results from algorithm B
            test: Statistical test to use ('t-test', 'mann-whitney')

        Returns:
            Test results
        """
        results = {}

        if test == 't-test':
            # Two-sample t-test
            statistic, pvalue = stats.ttest_ind(results_a, results_b)
            results['test'] = 't-test'
            results['statistic'] = statistic
            results['p_value'] = pvalue

        elif test == 'mann-whitney':
            # Mann-Whitney U test (non-parametric)
            statistic, pvalue = stats.mannwhitneyu(results_a, results_b)
            results['test'] = 'mann-whitney'
            results['statistic'] = statistic
            results['p_value'] = pvalue

        # Effect size (Cohen's d)
        mean_a = np.mean(results_a)
        mean_b = np.mean(results_b)
        std_a = np.std(results_a)
        std_b = np.std(results_b)
        pooled_std = np.sqrt((std_a**2 + std_b**2) / 2)

        if pooled_std > 0:
            cohens_d = (mean_a - mean_b) / pooled_std
        else:
            cohens_d = 0.0

        results['cohens_d'] = cohens_d
        results['mean_a'] = mean_a
        results['mean_b'] = mean_b

        # Interpretation
        if pvalue < 0.001:
            results['significance'] = 'highly significant (p < 0.001)'
        elif pvalue < 0.01:
            results['significance'] = 'very significant (p < 0.01)'
        elif pvalue < 0.05:
            results['significance'] = 'significant (p < 0.05)'
        else:
            results['significance'] = 'not significant (p >= 0.05)'

        return results

    def lifetime_analysis(
        self,
        degradation_history: np.ndarray,
        time_vector: np.ndarray,
        eol_threshold: float = 0.8
    ) -> Dict:
        """
        Analyze battery lifetime and degradation trends.

        Args:
            degradation_history: SOH values over time
            time_vector: Time vector (days, cycles, etc.)
            eol_threshold: End-of-life threshold (e.g., 80% capacity)

        Returns:
            Lifetime analysis results
        """
        results = {}

        # Current degradation rate
        if len(degradation_history) > 1:
            # Linear fit
            coeffs = np.polyfit(time_vector, degradation_history, 1)
            degradation_rate = -coeffs[0]  # Negative because SOH decreases

            results['degradation_rate'] = degradation_rate
            results['current_soh'] = degradation_history[-1]

            # Predict time to EOL
            time_to_eol = (degradation_history[-1] - eol_threshold) / degradation_rate
            results['predicted_time_to_eol'] = max(0, time_to_eol)

            # Confidence interval (assuming linear degradation)
            residuals = degradation_history - np.polyval(coeffs, time_vector)
            std_residual = np.std(residuals)
            results['degradation_uncertainty'] = std_residual

        # Capacity fade
        initial_soh = degradation_history[0]
        final_soh = degradation_history[-1]
        results['total_capacity_fade'] = (initial_soh - final_soh) / initial_soh * 100

        return results

    def cost_benefit_analysis(
        self,
        electricity_costs: np.ndarray,
        degradation_costs: float,
        charging_times: np.ndarray,
        baseline_costs: Optional[Dict] = None
    ) -> Dict:
        """
        Perform cost-benefit analysis.

        Args:
            electricity_costs: Electricity costs over time
            degradation_costs: Cost of battery degradation
            charging_times: Charging times
            baseline_costs: Baseline costs for comparison

        Returns:
            Cost-benefit analysis results
        """
        results = {}

        # Total costs
        total_electricity = np.sum(electricity_costs)
        total_degradation = degradation_costs
        total_cost = total_electricity + total_degradation

        results['total_cost'] = total_cost
        results['electricity_cost'] = total_electricity
        results['degradation_cost'] = total_degradation

        # Time value
        avg_charging_time = np.mean(charging_times)
        results['avg_charging_time'] = avg_charging_time

        # Comparison to baseline
        if baseline_costs:
            savings = baseline_costs['total_cost'] - total_cost
            savings_pct = (savings / baseline_costs['total_cost']) * 100

            results['cost_savings'] = savings
            results['cost_savings_pct'] = savings_pct

            time_diff = baseline_costs['avg_charging_time'] - avg_charging_time
            results['time_savings'] = time_diff

        return results

    def generate_report(
        self,
        analysis_results: Dict,
        save_path: Optional[str] = None
    ) -> str:
        """
        Generate comprehensive analysis report.

        Args:
            analysis_results: Dictionary of analysis results
            save_path: Path to save report

        Returns:
            Report string
        """
        report = []
        report.append("="*60)
        report.append("BATTERY MANAGEMENT SYSTEM ANALYSIS REPORT")
        report.append("="*60)
        report.append("")

        # Performance metrics
        if 'performance' in analysis_results:
            report.append("PERFORMANCE METRICS")
            report.append("-" * 40)
            perf = analysis_results['performance']
            for key, value in perf.items():
                if isinstance(value, float):
                    report.append(f"{key:30s}: {value:10.3f}")
                else:
                    report.append(f"{key:30s}: {value}")
            report.append("")

        # Comparison results
        if 'comparison' in analysis_results:
            report.append("ALGORITHM COMPARISON")
            report.append("-" * 40)
            comp_df = analysis_results['comparison']
            report.append(comp_df.to_string())
            report.append("")

        # Statistical tests
        if 'statistical_tests' in analysis_results:
            report.append("STATISTICAL SIGNIFICANCE")
            report.append("-" * 40)
            for test_name, test_results in analysis_results['statistical_tests'].items():
                report.append(f"\n{test_name}:")
                for key, value in test_results.items():
                    if isinstance(value, float):
                        report.append(f"  {key}: {value:.4f}")
                    else:
                        report.append(f"  {key}: {value}")
            report.append("")

        # Lifetime analysis
        if 'lifetime' in analysis_results:
            report.append("LIFETIME ANALYSIS")
            report.append("-" * 40)
            lifetime = analysis_results['lifetime']
            for key, value in lifetime.items():
                if isinstance(value, float):
                    report.append(f"{key:30s}: {value:10.3f}")
                else:
                    report.append(f"{key:30s}: {value}")
            report.append("")

        # Cost-benefit
        if 'cost_benefit' in analysis_results:
            report.append("COST-BENEFIT ANALYSIS")
            report.append("-" * 40)
            cb = analysis_results['cost_benefit']
            for key, value in cb.items():
                if isinstance(value, float):
                    report.append(f"{key:30s}: ${value:10.2f}")
                else:
                    report.append(f"{key:30s}: {value}")
            report.append("")

        report.append("="*60)
        report.append("END OF REPORT")
        report.append("="*60)

        report_str = "\n".join(report)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                f.write(report_str)

        return report_str

    def plot_comparison_charts(
        self,
        comparison_df: pd.DataFrame,
        save_dir: Optional[str] = None
    ):
        """
        Generate comparison visualization charts.

        Args:
            comparison_df: DataFrame from compare_algorithms
            save_dir: Directory to save plots
        """
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

        # Metrics to plot
        metrics = [
            'mean_reward',
            'success_rate',
            'avg_charging_time',
            'charging_efficiency',
            'degradation_rate'
        ]

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()

        for idx, metric in enumerate(metrics):
            if metric in comparison_df.columns:
                ax = axes[idx]
                ax.bar(comparison_df['algorithm'], comparison_df[metric])
                ax.set_title(metric.replace('_', ' ').title())
                ax.set_ylabel(metric)
                ax.tick_params(axis='x', rotation=45)
                ax.grid(True, axis='y', alpha=0.3)

        # Remove extra subplot
        fig.delaxes(axes[-1])

        plt.tight_layout()

        if save_dir:
            plt.savefig(Path(save_dir) / 'algorithm_comparison.png', dpi=300, bbox_inches='tight')
        else:
            plt.show()

    def export_results(self, results: Dict, filepath: str):
        """
        Export analysis results to JSON.

        Args:
            results: Analysis results dictionary
            filepath: Path to save JSON file
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            elif isinstance(obj, pd.DataFrame):
                return obj.to_dict()
            else:
                return obj

        serializable_results = convert_numpy(results)

        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"Results exported to {filepath}")
