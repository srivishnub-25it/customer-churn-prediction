import axios from 'axios';

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '') || 'http://127.0.0.1:5000/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 20000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export function extractErrorMessage(err, fallback = 'An unexpected error occurred.') {
  const data = err?.response?.data;
  if (data) {
    if (Array.isArray(data.details)) return data.details.join(' ');
    if (typeof data.details === 'string' && data.details.trim()) return data.details;
    if (typeof data.error === 'string' && data.error.trim()) return data.error;
  }
  if (err?.message) return err.message;
  return fallback;
}

export const churnApi = {
  getHealth: () => api.get('/health').then((r) => r.data),

  // Dashboard
  getDashboardStats: () => api.get('/dashboard/stats').then((r) => r.data),
  getDashboardCharts: () => api.get('/dashboard/charts').then((r) => r.data),

  // Prediction & Model
  predictChurn: (payload) => api.post('/predict', payload).then((r) => r.data),
  getModelMetrics: () => api.get('/model/metrics').then((r) => r.data),

  // Customers CRUD
  getCustomers: (params) => api.get('/customers', { params }).then((r) => r.data),
  getCustomerById: (id) => api.get(`/customers/${id}`).then((r) => r.data),
  createCustomer: (payload) => api.post('/customers', payload).then((r) => r.data),
  updateCustomer: (id, payload) => api.put(`/customers/${id}`, payload).then((r) => r.data),
  deleteCustomer: (id) => api.delete(`/customers/${id}`).then((r) => r.data),

  // Analytics
  getAnalytics: (params) => api.get('/analytics', { params }).then((r) => r.data),

  // Prediction History
  getPredictions: (params) => api.get('/predictions', { params }).then((r) => r.data),
  deletePrediction: (id) => api.delete(`/predictions/${id}`).then((r) => r.data),
  exportPredictionsUrl: (params = {}) => {
    const query = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '' && v !== 'All') {
        query.set(k, v);
      }
    });
    const qs = query.toString();
    return `${API_BASE_URL}/predictions/export${qs ? `?${qs}` : ''}`;
  },
};

export default api;
