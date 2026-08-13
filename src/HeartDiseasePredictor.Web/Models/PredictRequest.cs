namespace HeartDiseasePredictor.Web.Models;

/// <summary>
/// Patient vitals submitted from the prediction form/API.
/// </summary>
public class PredictRequest
{
    public float Age { get; set; }

    /// <summary>0 = female, 1 = male.</summary>
    public int Sex { get; set; }

    /// <summary>0-3: typical angina, atypical angina, non-anginal pain, asymptomatic.</summary>
    public int ChestPainType { get; set; }

    /// <summary>Resting blood pressure, mm Hg.</summary>
    public float RestingBloodPressure { get; set; }

    /// <summary>Serum cholesterol, mg/dl.</summary>
    public float Cholesterol { get; set; }

    /// <summary>1 if fasting blood sugar &gt; 120 mg/dl, else 0.</summary>
    public int FastingBloodSugar { get; set; }

    /// <summary>Resting ECG result, 0-2.</summary>
    public int RestingEcg { get; set; }

    /// <summary>Maximum heart rate achieved.</summary>
    public float MaxHeartRate { get; set; }

    /// <summary>1 if exercise induced angina, else 0.</summary>
    public int ExerciseInducedAngina { get; set; }

    /// <summary>ST depression induced by exercise relative to rest.</summary>
    public float Oldpeak { get; set; }

    /// <summary>Slope of the peak exercise ST segment, 0-2.</summary>
    public int StSlope { get; set; }

    /// <summary>Number of major vessels colored by fluoroscopy, 0-4.</summary>
    public int MajorVesselsCount { get; set; }

    /// <summary>Thalassemia result, 0-3.</summary>
    public int Thalassemia { get; set; }
}
