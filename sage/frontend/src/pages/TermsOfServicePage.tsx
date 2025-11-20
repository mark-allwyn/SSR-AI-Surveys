/**
 * Terms of Service Page
 * Displays terms of service information
 */

import React from 'react';
import {
  Box,
  Container,
  Typography,
  Paper,
  Divider,
} from '@mui/material';

const TermsOfServicePage: React.FC = () => {
  return (
    <Container maxWidth="md">
      <Paper sx={{ p: 4, my: 4 }}>
        <Typography variant="h3" component="h1" gutterBottom>
          Terms of Service
        </Typography>
        <Typography variant="body2" color="text.secondary" gutterBottom>
          Last Updated: {new Date().toLocaleDateString()}
        </Typography>

        <Divider sx={{ my: 3 }} />

        <Box sx={{ '& h5': { mt: 3, mb: 2 }, '& p': { mb: 2 } }}>
          <Typography variant="h5" component="h2">
            1. Acceptance of Terms
          </Typography>
          <Typography variant="body1">
            By accessing and using S.A.G.E (Synthetic Audience Generation Engine), you accept and agree to be bound
            by the terms and conditions of this agreement. If you do not agree to these terms, please do not use
            this service.
          </Typography>

          <Typography variant="h5" component="h2">
            2. Description of Service
          </Typography>
          <Typography variant="body1">
            S.A.G.E is a synthetic audience generation engine designed for creating, running, and analyzing surveys
            with AI-generated respondents. The service includes survey building tools, data collection capabilities,
            and analytical features.
          </Typography>

          <Typography variant="h5" component="h2">
            3. User Responsibilities
          </Typography>
          <Typography variant="body1">
            As a user of S.A.G.E, you agree to:
          </Typography>
          <Typography variant="body1" component="ul" sx={{ pl: 4 }}>
            <li>Use the service in compliance with all applicable laws and regulations</li>
            <li>Not attempt to gain unauthorized access to any part of the system</li>
            <li>Not use the service for any unlawful or prohibited purpose</li>
            <li>Maintain the confidentiality of any account credentials</li>
            <li>Not transmit any malicious code or attempt to disrupt the service</li>
          </Typography>

          <Typography variant="h5" component="h2">
            4. Intellectual Property
          </Typography>
          <Typography variant="body1">
            All content, features, and functionality of S.A.G.E are owned by the service provider and are protected
            by international copyright, trademark, and other intellectual property laws.
          </Typography>

          <Typography variant="h5" component="h2">
            5. User Content
          </Typography>
          <Typography variant="body1">
            You retain ownership of any surveys, questions, or content you create using S.A.G.E. By using the
            service, you grant us a license to use, store, and process this content solely for the purpose of
            providing the service to you.
          </Typography>

          <Typography variant="h5" component="h2">
            6. Disclaimer of Warranties
          </Typography>
          <Typography variant="body1">
            S.A.G.E is provided "as is" and "as available" without any warranties of any kind, either express or
            implied. We do not guarantee that the service will be uninterrupted, secure, or error-free.
          </Typography>

          <Typography variant="h5" component="h2">
            7. Limitation of Liability
          </Typography>
          <Typography variant="body1">
            To the maximum extent permitted by law, we shall not be liable for any indirect, incidental, special,
            consequential, or punitive damages resulting from your use or inability to use the service.
          </Typography>

          <Typography variant="h5" component="h2">
            8. Modifications to Terms
          </Typography>
          <Typography variant="body1">
            We reserve the right to modify these terms at any time. Continued use of the service after such
            modifications constitutes acceptance of the updated terms.
          </Typography>

          <Typography variant="h5" component="h2">
            9. Termination
          </Typography>
          <Typography variant="body1">
            We reserve the right to terminate or suspend access to the service at our discretion, without notice,
            for conduct that we believe violates these terms or is harmful to other users or the service.
          </Typography>

          <Typography variant="h5" component="h2">
            10. Contact Information
          </Typography>
          <Typography variant="body1">
            If you have any questions about these Terms of Service, please contact us through the appropriate
            channels.
          </Typography>
        </Box>
      </Paper>
    </Container>
  );
};

export default TermsOfServicePage;
