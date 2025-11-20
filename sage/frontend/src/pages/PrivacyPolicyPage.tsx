/**
 * Privacy Policy Page
 * Displays privacy policy information
 */

import React from 'react';
import {
  Box,
  Container,
  Typography,
  Paper,
  Divider,
} from '@mui/material';

const PrivacyPolicyPage: React.FC = () => {
  return (
    <Container maxWidth="md">
      <Paper sx={{ p: 4, my: 4 }}>
        <Typography variant="h3" component="h1" gutterBottom>
          Privacy Policy
        </Typography>
        <Typography variant="body2" color="text.secondary" gutterBottom>
          Last Updated: {new Date().toLocaleDateString()}
        </Typography>

        <Divider sx={{ my: 3 }} />

        <Box sx={{ '& h5': { mt: 3, mb: 2 }, '& p': { mb: 2 } }}>
          <Typography variant="h5" component="h2">
            1. Introduction
          </Typography>
          <Typography variant="body1">
            Welcome to S.A.G.E (Synthetic Audience Generation Engine). This privacy policy explains how we collect,
            use, and protect your information when you use our survey platform.
          </Typography>

          <Typography variant="h5" component="h2">
            2. Information We Collect
          </Typography>
          <Typography variant="body1">
            We collect information that you provide directly to us, including:
          </Typography>
          <Typography variant="body1" component="ul" sx={{ pl: 4 }}>
            <li>Survey responses and data</li>
            <li>Account information (if applicable)</li>
            <li>Usage data and analytics</li>
            <li>Technical information about your device and browser</li>
          </Typography>

          <Typography variant="h5" component="h2">
            3. How We Use Your Information
          </Typography>
          <Typography variant="body1">
            We use the information we collect to:
          </Typography>
          <Typography variant="body1" component="ul" sx={{ pl: 4 }}>
            <li>Provide and improve our survey services</li>
            <li>Generate synthetic audience data for research purposes</li>
            <li>Analyze and improve system performance</li>
            <li>Communicate with you about our services</li>
          </Typography>

          <Typography variant="h5" component="h2">
            4. Data Security
          </Typography>
          <Typography variant="body1">
            We implement appropriate technical and organizational measures to protect your personal information
            against unauthorized access, alteration, disclosure, or destruction.
          </Typography>

          <Typography variant="h5" component="h2">
            5. Data Retention
          </Typography>
          <Typography variant="body1">
            We retain your information for as long as necessary to provide our services and fulfill the purposes
            outlined in this privacy policy, unless a longer retention period is required by law.
          </Typography>

          <Typography variant="h5" component="h2">
            6. Your Rights
          </Typography>
          <Typography variant="body1">
            You have the right to:
          </Typography>
          <Typography variant="body1" component="ul" sx={{ pl: 4 }}>
            <li>Access your personal information</li>
            <li>Request correction of inaccurate data</li>
            <li>Request deletion of your data</li>
            <li>Opt-out of certain data processing activities</li>
          </Typography>

          <Typography variant="h5" component="h2">
            7. Contact Us
          </Typography>
          <Typography variant="body1">
            If you have any questions about this privacy policy, please contact us at the appropriate channels.
          </Typography>
        </Box>
      </Paper>
    </Container>
  );
};

export default PrivacyPolicyPage;
