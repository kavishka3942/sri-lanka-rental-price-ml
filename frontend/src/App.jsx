import { useEffect, useMemo, useState } from "react";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

const DEFAULT_PROPERTY_TYPES = [
  "Apartment",
  "House",
  "Annex",
  "Portion",
  "Room",
  "Villa",
  "Bungalow",
  "Office space",
  "Building",
  "Shop space",
  "Warehouse",
  "Other Commercial",
];

const DEFAULT_DISTRICTS = [
  "Colombo",
  "Gampaha",
  "Kandy",
  "Kalutara",
  "Galle",
  "Kurunegala",
  "Matara",
  "Ratnapura",
  "Anuradhapura",
  "Badulla",
  "Kegalle",
  "Jaffna",
  "unknown",
];

const POPULAR_AMENITIES = [
  "amenity_ac_rooms",
  "amenity_hot_water",
  "amenity_24_hour_security",
  "amenity_on_site_parking",
  "amenity_lifts",
  "amenity_gym",
  "amenity_swimming_pool",
  "amenity_backup_generator",
  "amenity_balcony",
  "amenity_internet",
  "amenity_fully_furnished",
  "amenity_gated_community",
];

const ALL_AMENITIES = [
  "amenity_24_hour_security",
  "amenity_3_phase_electricity",
  "amenity_ac_rooms",
  "amenity_attached_toilets",
  "amenity_backup_generator",
  "amenity_balcony",
  "amenity_bbq_area",
  "amenity_beachfront_sea_view",
  "amenity_brand_new",
  "amenity_business_center",
  "amenity_cable_sat_tv",
  "amenity_cafe_restaurant",
  "amenity_central_ac",
  "amenity_club_house",
  "amenity_fiber_internet",
  "amenity_fire_detection",
  "amenity_fully_furnished",
  "amenity_garage",
  "amenity_garbage_removal",
  "amenity_gated_community",
  "amenity_gym",
  "amenity_home_security_system",
  "amenity_hot_water",
  "amenity_internet",
  "amenity_jogging_track",
  "amenity_kids_play_area",
  "amenity_laundry",
  "amenity_lawn_garden",
  "amenity_lifts",
  "amenity_luxury_specs",
  "amenity_maids_room",
  "amenity_maids_toilet",
  "amenity_on_site_parking",
  "amenity_outdoor_garden",
  "amenity_overhead_water_storage",
  "amenity_pet_friendly",
  "amenity_private_entrance",
  "amenity_private_pool",
  "amenity_roof_top_garden",
  "amenity_separate_kitchen",
  "amenity_serviced_apartment",
  "amenity_sport_facilities",
  "amenity_swimming_pool",
  "amenity_waterfront_riverside",
];

const PRESETS = [
  {
    label: "Colombo 5 Apartment",
    data: {
      property_type: "Apartment",
      district: "Colombo",
      location: "Colombo 5",
      furnishing_status: "furnished",
      bedrooms: 3,
      bathrooms: 2,
      floor_area_sqft: 1500,
      land_perches: 0,
      floor_number: 5,
      car_parking_spaces: 1,
      deposit_months: 2,
      advance_months: 1,
      lease_term_months: 12,
      is_short_term: false,
      amenities: [
        "amenity_hot_water",
        "amenity_lifts",
        "amenity_gym",
        "amenity_swimming_pool",
        "amenity_24_hour_security",
        "amenity_ac_rooms",
      ],
    },
  },
  {
    label: "Nugegoda 3BR House",
    data: {
      property_type: "House",
      district: "Colombo",
      location: "Nugegoda",
      furnishing_status: "unfurnished",
      bedrooms: 3,
      bathrooms: 2,
      floor_area_sqft: 1800,
      land_perches: 10,
      floor_number: 0,
      car_parking_spaces: 2,
      deposit_months: 3,
      advance_months: 0,
      lease_term_months: 12,
      is_short_term: false,
      amenities: ["amenity_garage", "amenity_lawn_garden", "amenity_hot_water"],
    },
  },
  {
    label: "Kandy Annex",
    data: {
      property_type: "Annex",
      district: "Kandy",
      location: "Kandy",
      furnishing_status: "semi-furnished",
      bedrooms: 2,
      bathrooms: 1,
      floor_area_sqft: 850,
      land_perches: 0,
      floor_number: 0,
      car_parking_spaces: 1,
      deposit_months: 2,
      advance_months: 0,
      lease_term_months: 12,
      is_short_term: false,
      amenities: ["amenity_private_entrance", "amenity_on_site_parking"],
    },
  },
];

function formatAmenityLabel(key) {
  return key
    .replace(/^amenity_/, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export default function App() {
  const [form, setForm] = useState(PRESETS[0].data);
  const [showAllAmenities, setShowAllAmenities] = useState(false);
  const [modelInfo, setModelInfo] = useState(null);
  const [apiStatus, setApiStatus] = useState({ state: "checking", message: "Checking API..." });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [prediction, setPrediction] = useState(null);

  useEffect(() => {
    if (!API_BASE_URL) {
      setApiStatus({
        state: "error",
        message: "VITE_API_BASE_URL is not configured",
      });
      return;
    }

    let cancelled = false;
    async function loadInfo() {
      try {
        const [healthRes, infoRes] = await Promise.all([
          fetch(`${API_BASE_URL}/health`),
          fetch(`${API_BASE_URL}/model-info`),
        ]);
        if (!healthRes.ok) {
          throw new Error(`Health check returned ${healthRes.status}`);
        }
        const healthData = await healthRes.json();
        const infoData = infoRes.ok ? await infoRes.json() : null;
        if (!cancelled) {
          setModelInfo(infoData);
          setApiStatus({
            state: healthData.model_loaded ? "ok" : "error",
            message: healthData.model_loaded
              ? `Model v${healthData.model_version} Ready`
              : "Model not loaded",
          });
        }
      } catch (err) {
        if (!cancelled) {
          setApiStatus({
            state: "error",
            message: "API unreachable",
          });
        }
      }
    }
    loadInfo();
    return () => {
      cancelled = true;
    };
  }, []);

  const propertyTypes = modelInfo?.sample_options?.property_types?.length
    ? modelInfo.sample_options.property_types
    : DEFAULT_PROPERTY_TYPES;
  const districts = modelInfo?.sample_options?.districts?.length
    ? modelInfo.sample_options.districts
    : DEFAULT_DISTRICTS;
  const locationSuggestions = modelInfo?.sample_options?.locations || [
    "Colombo 5",
    "Colombo 3",
    "Colombo 7",
    "Rajagiriya",
    "Nugegoda",
    "Dehiwala",
    "Battaramulla",
    "Mount Lavinia",
    "Kandy",
    "Negombo",
  ];
  const amenitiesPool = useMemo(() => {
    const supported = modelInfo?.supported_amenities?.length
      ? modelInfo.supported_amenities
      : ALL_AMENITIES;
    return showAllAmenities
      ? supported
      : POPULAR_AMENITIES.filter((a) => supported.includes(a));
  }, [modelInfo, showAllAmenities]);

  function updateField(name, value) {
    setForm((prev) => ({ ...prev, [name]: value }));
  }

  function toggleAmenity(key) {
    setForm((prev) => {
      const exists = prev.amenities.includes(key);
      return {
        ...prev,
        amenities: exists
          ? prev.amenities.filter((item) => item !== key)
          : [...prev.amenities, key],
      };
    });
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    if (!API_BASE_URL) {
      setError("VITE_API_BASE_URL is not configured. Set it in frontend/.env or Vercel environment variables.");
      return;
    }
    if (!form.location.trim()) {
      setError("Location is required (e.g., Colombo 5, Nugegoda, Kandy).");
      return;
    }

    const numericFields = [
      "bedrooms",
      "bathrooms",
      "floor_area_sqft",
      "land_perches",
      "floor_number",
      "car_parking_spaces",
      "deposit_months",
      "advance_months",
      "lease_term_months",
    ];
    for (const key of numericFields) {
      const val = Number(form[key]);
      if (Number.isNaN(val) || val < 0) {
        setError(`${key.replace(/_/g, " ")} must be zero or a positive number.`);
        return;
      }
    }

    setLoading(true);
    try {
      const payload = {
        ...form,
        bedrooms: Number(form.bedrooms),
        bathrooms: Number(form.bathrooms),
        floor_area_sqft: Number(form.floor_area_sqft),
        land_perches: Number(form.land_perches),
        floor_number: Number(form.floor_number),
        car_parking_spaces: Number(form.car_parking_spaces),
        deposit_months: Number(form.deposit_months),
        advance_months: Number(form.advance_months),
        lease_term_months: Number(form.lease_term_months),
      };

      const res = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await res.json();
      if (!res.ok) {
        const msg = Array.isArray(body.detail)
          ? body.detail.map((d) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join("; ")
          : body.detail || `Prediction failed (${res.status})`;
        throw new Error(msg);
      }
      setPrediction(body);
    } catch (err) {
      setError(err.message || "Failed to connect to the prediction API.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page">
      <header className="header">
        <div>
          <span className="eyebrow">CM3720 Machine Learning · Sri Lanka Real Estate</span>
          <h1>Sri Lankan Residential Rental Price Estimator</h1>
          <p className="subtitle">
            Estimate monthly rent in LKR from Sri Lankan property attributes, location, lease terms, and amenities using a tuned LightGBM regression model.
          </p>
        </div>
        <div className="status-pill" aria-live="polite">
          <span className={`dot ${apiStatus.state === "ok" ? "ok" : apiStatus.state === "error" ? "err" : ""}`} />
          <span>{apiStatus.message}</span>
        </div>
      </header>

      <div className="preset-bar">
        <span className="preset-label">Quick examples:</span>
        {PRESETS.map((preset) => (
          <button
            key={preset.label}
            type="button"
            className="preset-btn"
            onClick={() => {
              setForm(preset.data);
              setError("");
            }}
          >
            {preset.label}
          </button>
        ))}
      </div>

      <div className="layout">
        <form className="card" onSubmit={handleSubmit}>
          {error && (
            <div className="alert alert-error" role="alert">
              {error}
            </div>
          )}

          <h2 className="section-title">Location & Property Type</h2>
          <div className="grid-2">
            <div className="field">
              <label htmlFor="property_type">Property Type</label>
              <select
                id="property_type"
                value={form.property_type}
                onChange={(e) => updateField("property_type", e.target.value)}
              >
                {propertyTypes.map((pt) => (
                  <option key={pt} value={pt}>
                    {pt}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="district">District</label>
              <select
                id="district"
                value={form.district}
                onChange={(e) => updateField("district", e.target.value)}
              >
                {districts.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="location">Location / Suburb</label>
              <input
                id="location"
                list="location-options"
                value={form.location}
                onChange={(e) => updateField("location", e.target.value)}
                placeholder="e.g., Colombo 5, Nugegoda, Kandy"
                required
              />
              <datalist id="location-options">
                {locationSuggestions.map((loc) => (
                  <option key={loc} value={loc} />
                ))}
              </datalist>
            </div>

            <div className="field">
              <label htmlFor="furnishing_status">Furnishing Status</label>
              <select
                id="furnishing_status"
                value={form.furnishing_status}
                onChange={(e) => updateField("furnishing_status", e.target.value)}
              >
                <option value="furnished">Furnished</option>
                <option value="semi-furnished">Semi-furnished</option>
                <option value="unfurnished">Unfurnished</option>
                <option value="unknown">Not specified</option>
              </select>
            </div>
          </div>

          <h2 className="section-title">Dimensions & Features</h2>
          <div className="grid-3">
            <div className="field">
              <label htmlFor="bedrooms">Bedrooms</label>
              <input
                id="bedrooms"
                type="number"
                min="0"
                max="20"
                step="1"
                value={form.bedrooms}
                onChange={(e) => updateField("bedrooms", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="bathrooms">Bathrooms</label>
              <input
                id="bathrooms"
                type="number"
                min="0"
                max="20"
                step="1"
                value={form.bathrooms}
                onChange={(e) => updateField("bathrooms", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="floor_area_sqft">Floor Area (sq ft)</label>
              <input
                id="floor_area_sqft"
                type="number"
                min="0"
                max="150000"
                step="50"
                value={form.floor_area_sqft}
                onChange={(e) => updateField("floor_area_sqft", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="land_perches">Land Size (perches)</label>
              <input
                id="land_perches"
                type="number"
                min="0"
                max="1000"
                step="0.5"
                value={form.land_perches}
                onChange={(e) => updateField("land_perches", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="floor_number">Floor Number</label>
              <input
                id="floor_number"
                type="number"
                min="0"
                max="80"
                step="1"
                value={form.floor_number}
                onChange={(e) => updateField("floor_number", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="car_parking_spaces">Parking Spaces</label>
              <input
                id="car_parking_spaces"
                type="number"
                min="0"
                max="50"
                step="1"
                value={form.car_parking_spaces}
                onChange={(e) => updateField("car_parking_spaces", e.target.value)}
              />
            </div>
          </div>

          <h2 className="section-title">Lease Conditions</h2>
          <div className="grid-3">
            <div className="field">
              <label htmlFor="deposit_months">Deposit (months)</label>
              <input
                id="deposit_months"
                type="number"
                min="0"
                max="60"
                step="1"
                value={form.deposit_months}
                onChange={(e) => updateField("deposit_months", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="advance_months">Advance (months)</label>
              <input
                id="advance_months"
                type="number"
                min="0"
                max="72"
                step="1"
                value={form.advance_months}
                onChange={(e) => updateField("advance_months", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="lease_term_months">Min Lease (months)</label>
              <input
                id="lease_term_months"
                type="number"
                min="0"
                max="120"
                step="1"
                value={form.lease_term_months}
                onChange={(e) => updateField("lease_term_months", e.target.value)}
              />
            </div>
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={form.is_short_term}
              onChange={(e) => updateField("is_short_term", e.target.checked)}
            />
            <span>Short-term rental listing</span>
          </label>

          <h2 className="section-title">
            Amenities ({form.amenities.length} selected)
          </h2>
          <div className="amenities-grid">
            {amenitiesPool.map((amenityKey) => (
              <label key={amenityKey} className="amenity-item">
                <input
                  type="checkbox"
                  checked={form.amenities.includes(amenityKey)}
                  onChange={() => toggleAmenity(amenityKey)}
                />
                <span>{formatAmenityLabel(amenityKey)}</span>
              </label>
            ))}
          </div>

          <button
            type="button"
            className="toggle-btn"
            onClick={() => setShowAllAmenities((v) => !v)}
          >
            {showAllAmenities ? "Show popular amenities only" : `Show all ${ALL_AMENITIES.length} amenities`}
          </button>

          <button type="submit" className="submit-btn" disabled={loading}>
            {loading ? "Estimating monthly rent..." : "Predict Monthly Rent (LKR)"}
          </button>
        </form>

        <aside className="card result-card">
          <h2 className="section-title">Estimated Monthly Rent</h2>

          {prediction ? (
            <div className="price-box">
              <div className="price-label">Predicted Asking Rent</div>
              <p className="price-value">{prediction.formatted_prediction}</p>
              <p className="price-sub">
                Model: {prediction.model_name} (v{prediction.model_version})
              </p>
            </div>
          ) : (
            <div className="price-box">
              <div className="price-label">Ready to Estimate</div>
              <p className="price-value">LKR —</p>
              <p className="price-sub">
                Enter property details and click Predict Monthly Rent.
              </p>
            </div>
          )}

          {prediction?.explanation && (
            <section className="explanation-card" aria-labelledby="explanation-title">
              <div className="explanation-heading">
                <div>
                  <span className="xai-badge">Explainable AI</span>
                  <h3 id="explanation-title">Why this estimate?</h3>
                </div>
                <span className="shap-method">TreeSHAP</span>
              </div>
              <p className="baseline-text">
                The model starts from a baseline of approximately{" "}
                <strong>LKR {Number(prediction.explanation.base_rent_lkr).toLocaleString()}</strong>
                {" "}and adjusts it using this property's features.
              </p>
              <div className="factor-list">
                {prediction.explanation.top_factors.map((factor) => {
                  const magnitude = Math.min(
                    100,
                    Math.max(8, Math.abs(factor.approximate_percent_change)),
                  );
                  return (
                    <div className="factor" key={factor.feature}>
                      <div className="factor-topline">
                        <span className="factor-name">{factor.label}</span>
                        <span className={`factor-impact ${factor.direction}`}>
                          {factor.direction === "raises" ? "+" : ""}
                          {factor.approximate_percent_change.toFixed(1)}%
                        </span>
                      </div>
                      <div className="factor-value">{factor.value}</div>
                      <div className="factor-track" aria-hidden="true">
                        <span
                          className={`factor-bar ${factor.direction}`}
                          style={{ width: `${magnitude}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="explanation-note">{prediction.explanation.note}</p>
            </section>
          )}

          <div className="meta-list">
            <div className="meta-row">
              <span>Selected Property</span>
              <span>{form.property_type} · {form.location}</span>
            </div>
            <div className="meta-row">
              <span>Size & Rooms</span>
              <span>{form.bedrooms} BD / {form.bathrooms} BA · {form.floor_area_sqft} sqft</span>
            </div>
            <div className="meta-row">
              <span>Active Amenities</span>
              <span>{form.amenities.length}</span>
            </div>
            {modelInfo && (
              <>
                <div className="meta-row">
                  <span>Dataset Version</span>
                  <span>{modelInfo.dataset_version}</span>
                </div>
                <div className="meta-row">
                  <span>Verified Test MAE</span>
                  <span>
                    {modelInfo.test_mae_lkr != null
                      ? `LKR ${Number(modelInfo.test_mae_lkr).toLocaleString()}`
                      : "—"}
                  </span>
                </div>
                <div className="meta-row">
                  <span>MLflow Run ID</span>
                  <span>{modelInfo.mlflow_run_id}</span>
                </div>
              </>
            )}
          </div>

          <div className="disclaimer">
            <strong>Note:</strong> This prediction is an automated statistical estimate based on historical online Sri Lankan rental advertisements, not a formal property valuation.
          </div>
        </aside>
      </div>
    </div>
  );
}
