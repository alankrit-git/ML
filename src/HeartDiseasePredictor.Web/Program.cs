using HeartDiseasePredictor.Web.Models;
using HeartDiseasePredictor.Web.Services;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddSingleton<HeartDiseaseModelService>();

var app = builder.Build();

app.UseDefaultFiles();
app.UseStaticFiles();

app.MapPost("/api/predict", (PredictRequest request, HeartDiseaseModelService modelService) =>
{
    var validationError = Validate(request);
    if (validationError is not null)
    {
        return Results.BadRequest(new { error = validationError });
    }

    var response = modelService.Predict(request);
    return Results.Ok(response);
});

app.Run();

static string? Validate(PredictRequest r)
{
    if (r.Age is < 1 or > 120) return "Age must be between 1 and 120.";
    if (r.Sex is not (0 or 1)) return "Sex must be 0 (female) or 1 (male).";
    if (r.ChestPainType is < 0 or > 3) return "ChestPainType must be between 0 and 3.";
    if (r.RestingBloodPressure is < 50 or > 250) return "RestingBloodPressure must be between 50 and 250 mm Hg.";
    if (r.Cholesterol is < 50 or > 700) return "Cholesterol must be between 50 and 700 mg/dl.";
    if (r.FastingBloodSugar is not (0 or 1)) return "FastingBloodSugar must be 0 or 1.";
    if (r.RestingEcg is < 0 or > 2) return "RestingEcg must be between 0 and 2.";
    if (r.MaxHeartRate is < 50 or > 250) return "MaxHeartRate must be between 50 and 250.";
    if (r.ExerciseInducedAngina is not (0 or 1)) return "ExerciseInducedAngina must be 0 or 1.";
    if (r.Oldpeak is < 0 or > 10) return "Oldpeak must be between 0 and 10.";
    if (r.StSlope is < 0 or > 2) return "StSlope must be between 0 and 2.";
    if (r.MajorVesselsCount is < 0 or > 4) return "MajorVesselsCount must be between 0 and 4.";
    if (r.Thalassemia is < 0 or > 3) return "Thalassemia must be between 0 and 3.";
    return null;
}
